"""Read-only snapshot for the QQ status card. No network probes or chat history."""
import json
import sqlite3
import time
from datetime import datetime, timedelta

from nonebot import logger

from src.onebot_accounts import status_accounts

from . import usage_db
from .config import config
from .conversation import session_key
from .memory import memory_manager
from .models import model_manager
from .providers import planner_decision_spec
from .roles import SPECIAL_TOOL_ROLES, resolve_role, role_available, shared_fallback

ROLE_NAMES = {
    "chat": "聊天", "planner": "规划", "participation": "参与", "decision": "预判",
    "memory": "记忆", "general": "通用", "vision": "识图", "search": "搜索",
    "image_gen": "生图", "tts": "语音",
}
LEGACY_ROLES = {"summary": "memory", "important_info": "memory", "briefing": "general", "news_interest": "general"}


async def last_reply_path(session_id, since):
    """Both stages and a confirmed text delivery must belong to the same run."""
    db = await memory_manager._get_db()
    async with db.execute("""
        SELECT json_extract(state_json, '$.final_answer.delivered_at'),
               json_extract(state_json, '$.final_answer.model_path')
        FROM agent_runs
        WHERE session_id=? AND updated_at>=? AND status='complete'
          AND json_extract(state_json, '$.final_answer.delivered_at')>=?
          AND json_array_length(state_json, '$.final_answer.model_path')=2
        ORDER BY json_extract(state_json, '$.final_answer.delivered_at') DESC LIMIT 1
    """, (session_id, since.timestamp(), since.timestamp())) as cursor:
        row = await cursor.fetchone()
    if row:
        return {"at": datetime.fromtimestamp(row[0], tz=since.tzinfo), "stages": json.loads(row[1])}
    return None


def model_routes(calls):
    """Latest outcome at each position, not a reconstruction of a single request."""
    from .participation import participation_router
    from .web_search import _search_pause_until

    now = time.monotonic()
    shared = model_manager._available_candidates(shared_fallback())
    fallback = [{"spec": spec, "state": "idle"} for spec in shared]
    routes = {}
    for role, label in ROLE_NAMES.items():
        # The Decisions endpoint has its own availability and cooldown even if
        # the same model also handles regular participation.
        if role == "decision":
            shortcut = planner_decision_spec(config.planner_decision_model, config.openai_api_key)
            if not shortcut:
                continue
            candidates = [shortcut]
        elif not role_available(role):
            continue
        elif role == "search":
            # Native web search numbers its original chain before checking providers.
            primary, rest = resolve_role(role)
            candidates = [primary, *rest]
        else:
            _, candidates = model_manager._resolve_candidates(role=role)
        states = []
        for spec in candidates:
            until = 0
            if role == "decision":
                until = participation_router._paused_until.get(spec, 0)
            elif role == "search":
                until = _search_pause_until.get(spec.partition(":")[0], 0)
            elif role not in SPECIAL_TOOL_ROLES:
                until = model_manager._model_cooldowns.get(spec, (0,))[0]
            states.append("paused" if until > now else "idle")
        local = len(candidates) - (0 if role in SPECIAL_TOOL_ROLES or role == "decision" else len(shared))
        routes[role] = {"label": label, "candidates": candidates, "states": states,
                        "local": local, "success": None, "latest": None}
        for i, state in enumerate(states[local:]):
            fallback[i]["state"] = state

    for role, spec, attempt, success, stamp in calls:
        route = routes.get(LEGACY_ROLES.get(role, role))
        if not route or not isinstance(attempt, int) or not 0 <= attempt < len(route["states"]):
            continue
        # Session overrides and earlier configurations must not recolor a different model.
        if route["candidates"][attempt] != spec:
            continue
        if route["latest"] is None:
            route["latest"] = stamp
        if route["states"][attempt] == "idle":
            route["states"][attempt] = "ok" if success else "error"
        # Positions are relative to the end of each role's own chain, even if the
        # same model also occurs earlier or the role has a different chain length.
        slot = attempt - route["local"]
        if slot >= 0 and fallback[slot]["state"] == "idle":
            fallback[slot]["state"] = route["states"][attempt]
        if success and route["success"] is None:
            route["success"] = {"at": stamp, "spec": spec, "attempt": attempt}
    return {"routes": list(routes.values()), "fallback": fallback}


async def status_snapshot(self_id, user_id, group_id=None):
    now = datetime.now().astimezone()
    since = now - timedelta(hours=24)
    path, calls, available = None, [], True
    try:
        calls = await usage_db.recent_candidates(since.replace(tzinfo=None))
        path = await last_reply_path(session_key(user_id, group_id), since)
    except sqlite3.Error as exc:
        available = False
        logger.warning(f"[status] 读取调用记录失败: {type(exc).__name__}")
    routing = model_routes(calls)
    if path:
        # The shared tail can start at a different offset in a session override.
        shared = routing["fallback"]
        for stage in path["stages"]:
            if stage.get("count") and not stage.get("decision"):
                slot = len(shared) - (stage["count"] - stage["attempt"])
                if 0 <= slot < len(shared) and shared[slot]["spec"] == stage["spec"]:
                    stage["global_slot"] = slot + 1
    return {
        "now": now, "group": group_id is not None, "available": available,
        "accounts": status_accounts(self_id, group_id),
        "override": memory_manager.get_session_model(0 if group_id else user_id, group_id),
        "path": path, **routing,
    }
