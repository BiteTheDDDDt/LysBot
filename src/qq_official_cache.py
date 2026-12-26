"""Bounded, short-lived SQLite context for QQ-official OneBot messages."""
import asyncio
import sqlite3
import time
from contextlib import closing

from nonebot import logger

from src.plugins.llm_chat.paths import data_path


_MAX_ROWS = 4096
_MAX_AGE_SECONDS = 7 * 24 * 60 * 60


def _database_path():
    return data_path("qq-official-messages.sqlite3")


def _connect():
    path = _database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=1.0)
    connection.execute("PRAGMA busy_timeout=1000")
    connection.execute(
        """CREATE TABLE IF NOT EXISTS message_context (
            scope_type TEXT NOT NULL,
            scope_id TEXT NOT NULL,
            lookup_type TEXT NOT NULL,
            lookup_value TEXT NOT NULL,
            message_id TEXT NOT NULL,
            sender_id TEXT NOT NULL,
            sender_name TEXT NOT NULL,
            excerpt TEXT NOT NULL,
            is_bot INTEGER NOT NULL,
            avatar_url TEXT NOT NULL,
            created_at REAL NOT NULL,
            PRIMARY KEY (scope_type, scope_id, lookup_type, lookup_value)
        )"""
    )
    return connection


def _store(scope_type, scope_id, lookups, message):
    now = time.time()
    with closing(_connect()) as connection:
        with connection:
            connection.executemany(
            """INSERT INTO message_context (
                scope_type, scope_id, lookup_type, lookup_value, message_id,
                sender_id, sender_name, excerpt, is_bot, avatar_url, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(scope_type, scope_id, lookup_type, lookup_value) DO UPDATE SET
                message_id=excluded.message_id, sender_id=excluded.sender_id,
                sender_name=excluded.sender_name, excerpt=excluded.excerpt,
                is_bot=excluded.is_bot, avatar_url=excluded.avatar_url,
                created_at=excluded.created_at""",
            [
                (scope_type, scope_id, lookup_type, lookup_value,
                 message["message_id"], message["sender_id"], message["sender_name"],
                 message["excerpt"], int(message["is_bot"]), message["avatar_url"], now)
                for lookup_type, lookup_value in lookups
            ],
        )
            connection.execute("DELETE FROM message_context WHERE created_at < ?", (now - _MAX_AGE_SECONDS,))
            connection.execute(
            """DELETE FROM message_context WHERE rowid NOT IN (
                SELECT rowid FROM message_context ORDER BY created_at DESC LIMIT ?
            )""",
                (_MAX_ROWS,),
            )


async def remember_message(scope_type, scope_id, lookups, message):
    if not lookups:
        return
    await _cache_io("write", _store, scope_type, scope_id, lookups, message)


async def _cache_io(operation, action, *args):
    try:
        return await asyncio.to_thread(action, *args)
    except (OSError, sqlite3.Error) as error:
        logger.debug(f"QQ 官方消息缓存 {operation} 失败：{type(error).__name__}")
        return None


def _lookup(scope_type, scope_id, lookup_type, lookup_value):
    with closing(_connect()) as connection:
        row = connection.execute(
            """SELECT message_id, sender_id, sender_name, excerpt, is_bot, avatar_url
               FROM message_context
               WHERE scope_type=? AND scope_id=? AND lookup_type=? AND lookup_value=?
                 AND created_at >= ?""",
            (scope_type, scope_id, lookup_type, lookup_value, time.time() - _MAX_AGE_SECONDS),
        ).fetchone()
    if row is None:
        return None
    return {
        "message_id": row[0], "sender_id": row[1], "sender_name": row[2],
        "excerpt": row[3], "is_bot": bool(row[4]), "avatar_url": row[5],
    }


async def find_message(scope_type, scope_id, *, msg_idx="", message_id=""):
    for lookup_type, lookup_value in (("msg_idx", msg_idx), ("message_id", message_id)):
        if not lookup_value:
            continue
        row = await _cache_io("read", _lookup, scope_type, str(scope_id), lookup_type, str(lookup_value))
        if row is not None:
            return row
    return None


async def find_sender(group_id, user_id):
    return await _cache_io("read", _lookup, "group", str(group_id), "sender", str(user_id))
