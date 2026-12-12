"""Runtime readiness with database integrity and QQ connection state."""
import asyncio
import json
import os
import sqlite3
import time
from contextlib import closing

from nonebot import get_bots, logger

from src.onebot_accounts import AccountStatus, accounts
from .paths import data_path

_task = None


def check_database() -> bool:
    path = data_path("history.db").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
        db.execute("PRAGMA query_only=ON")
        return db.execute("PRAGMA quick_check(1)").fetchall() == [("ok",)]


async def check_onebot_online() -> bool | None:
    bots = dict(get_bots())
    await accounts.observe(bots, time.monotonic())
    # Record the gateway build once per connection, independently of QQ readiness.
    for key, bot in bots.items():
        if accounts.is_online(bot) and key not in accounts.gateway_versions:
            try:
                info = await bot.get_version_info(_timeout=2)
            except Exception:
                info = None
            if accounts.is_current(bot):
                accounts.gateway_versions[key] = str(info.get("app_version") or "") if isinstance(info, dict) else ""
    return service_online(accounts.statuses())


def service_online(statuses) -> bool | None:
    states = (statuses[accounts.active],) if accounts.enabled else statuses.values()
    if AccountStatus.ONLINE in states:
        return True
    if not states or any(s in (AccountStatus.UNKNOWN, AccountStatus.DEGRADED) for s in states):
        return None
    return False


def write_health(database_ok: bool, error: str = "") -> None:
    from .conversation import task_snapshot
    path = data_path("health.json")
    temporary = path.with_suffix(".tmp")
    connected = get_bots()
    statuses = accounts.statuses()
    temporary.write_text(json.dumps({
        "pid": os.getpid(), "updated_at": time.time(), "plugin_ready": True,
        "database_ok": database_ok, "onebot_connected": bool(connected),
        "qq_online": service_online(statuses),
        "account_statuses": statuses,
        "gateway_versions": accounts.gateway_versions,
        "blocked_qq": sorted(key for key, state in statuses.items() if state == AccountStatus.BLOCKED),
        **({"active_qq": accounts.active, "standby_connected": accounts.standby in connected} if accounts.enabled else {}),
        "error": error,
        "work": task_snapshot(),
    }), encoding="utf-8")
    temporary.replace(path)


async def _monitor() -> None:
    ok, error = False, "database check pending"
    next_check = 0.0
    try:
        while True:
            if time.monotonic() >= next_check:
                try:
                    ok = await asyncio.to_thread(check_database)
                    error = "" if ok else "database integrity check failed"
                except Exception as exc:
                    ok, error = False, f"{type(exc).__name__}: {exc}"
                if not ok:
                    logger.error(f"[health] {error}")
                next_check = time.monotonic() + 60
            accounts.connections_changed.clear()
            await check_onebot_online()
            write_health(ok, error)
            try:
                await asyncio.wait_for(accounts.connections_changed.wait(), timeout=10)
            except TimeoutError:
                pass
    finally:
        data_path("health.json").unlink(missing_ok=True)


def start() -> None:
    global _task
    if _task is None or _task.done():
        write_health(False, "database check pending")
        _task = asyncio.create_task(_monitor(), name="bot-health")


async def close() -> None:
    global _task
    if _task:
        _task.cancel()
        await asyncio.gather(_task, return_exceptions=True)
        _task = None
