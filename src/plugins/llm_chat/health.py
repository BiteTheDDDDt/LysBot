"""Runtime readiness with database integrity and QQ connection state."""
import asyncio
import json
import os
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from nonebot import get_bots, logger

from src.onebot_accounts import AccountStatus, accounts

from .paths import data_path

_task = None


def check_database(*, integrity: bool = False, stop: threading.Event | None = None) -> bool:
    path = data_path("history.db").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
        db.execute("PRAGMA query_only=ON")
        if not integrity:
            # Touch the actual message B-tree. Empty tables are valid on a fresh install.
            db.execute("SELECT id FROM messages_detail ORDER BY id DESC LIMIT 1").fetchone()
            return True
        if stop is not None:
            db.set_progress_handler(stop.is_set, 10000)
        return db.execute("PRAGMA quick_check(1)").fetchall() == [("ok",)]


def _record_integrity(ok: bool | None, error: str = "") -> dict:
    now = datetime.now().astimezone()
    slot = now.replace(hour=4, minute=0, second=0, microsecond=0)
    next_at = (slot if now < slot else slot + timedelta(days=1)).timestamp()
    result = {"checked_at": now.timestamp() if ok is not None else None, "ok": ok, "error": error, "next_at": next_at}
    path = data_path("database-integrity.json")
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(result), encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:
        logger.warning(f"[health] Cannot save database check status: {type(exc).__name__}")
    return result


def _last_integrity() -> dict:
    try:
        result = json.loads(data_path("database-integrity.json").read_text(encoding="utf-8"))
        if isinstance(result["next_at"], (int, float)) and isinstance(result["error"], str):
            return result
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError, KeyError) as exc:
        logger.warning(f"[health] Cannot read database check status: {type(exc).__name__}")
    # Persist the very first deadline too, so restarts cannot postpone it indefinitely.
    return _record_integrity(None)


@dataclass
class _DatabaseHealth:
    probe_error: str = "database check pending"
    integrity: dict = field(default_factory=_last_integrity)

    @property
    def error(self) -> str:
        return self.probe_error or self.integrity.get("error", "")

    async def probe(self):
        while True:
            try:
                self.probe_error = "" if await asyncio.to_thread(check_database) else "database read failed"
            except (sqlite3.Error, OSError) as exc:
                self.probe_error = f"database read failed: {type(exc).__name__}"
            if self.probe_error:
                logger.error(f"[health] {self.probe_error}")
            await asyncio.sleep(60)

    async def daily(self):
        # A missed check runs after startup. A cold scan can take minutes, so it
        # must not delay the regular read probe or QQ failover.
        while True:
            await asyncio.sleep(60)
            await self.check_if_due()

    async def check_if_due(self):
        if self.probe_error or self.integrity["next_at"] > time.time():
            return
        stop = threading.Event()
        worker = asyncio.create_task(asyncio.to_thread(check_database, integrity=True, stop=stop))
        try:
            ok = await asyncio.shield(worker)
            error = "" if ok else "database integrity check failed"
        except asyncio.CancelledError:
            stop.set()
            await asyncio.gather(worker, return_exceptions=True)
            raise
        except (sqlite3.Error, OSError) as exc:
            ok, error = False, f"database integrity check failed: {type(exc).__name__}"
        if error:
            logger.error(f"[health] {error}")
        self.integrity = _record_integrity(ok, error)


async def check_onebot_online() -> bool | None:
    bots = dict(get_bots())
    await accounts.observe(bots, time.monotonic())
    # Record the gateway build once per connection, independently of QQ readiness.
    for key, bot in bots.items():
        if accounts.is_online(bot) and key not in accounts.gateway_versions:
            try:
                info = await bot.get_version_info(_timeout=2)
            except Exception:  # noqa: BLE001 - optional version lookup must not interrupt account monitoring.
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


def write_health(database_ok: bool, error: str = "", *, integrity: dict | None = None) -> None:
    from .conversation import task_snapshot
    path = data_path("health.json")
    temporary = path.with_suffix(".tmp")
    connected = get_bots()
    statuses = accounts.statuses()
    temporary.write_text(json.dumps({
        "pid": os.getpid(), "updated_at": time.time(), "plugin_ready": True,
        "database_ok": database_ok, "onebot_connected": bool(connected),
        "database_integrity": integrity or None,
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
    database = _DatabaseHealth()
    try:
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(database.probe())
            tasks.create_task(database.daily())
            while True:
                accounts.connections_changed.clear()
                await check_onebot_online()
                write_health(not database.error, database.error, integrity=database.integrity)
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
