"""Published briefing/news persistence using the shared memory transaction lock."""
import asyncio
import json
import random
import re
from collections import defaultdict, deque
from datetime import date, datetime, timedelta
from typing import Awaitable, Callable, List, Optional

import aiosqlite

from .logging_setup import memory_logger as _log
from .sqlite_utils import measured_write_lock, SQLITE_WRITE_RETRIES, SQLITE_WRITE_RETRY_BASE_DELAY
from .model_types import Message
from .config import config

_LINE_CONTENT_LIMIT = 1200


def authored_text(content: str) -> str:
    """Read the user's own words without quoted, forwarded or image descriptions."""
    text = str(content or "").strip()
    if "\n\n用户消息:" in text:
        text = text.rsplit("\n\n用户消息:", 1)[1].strip()
    if "[当前消息]" in text:
        text = text.rsplit("[当前消息]", 1)[1].strip()
    text = re.sub(r"^【群员-[^】]+】\s*", "", text)
    if text.startswith(("[引用回复]", "[合并转发]", "[合并转发预览]", "[仅分享图片", "[图片识别失败]", "[图片引用:")):
        return ""
    text = text.split("\n[图片引用:", 1)[0].strip()
    # Older rows predate the explicit has_authored_text flag.
    if text in {"[未附文字]", "[图片下载失败]", "[收到图片，等待识别]", "[图片暂未识别：后台繁忙]",
                "[收到合并转发，等待展开]", "[引用消息，等待展开]", "[收到提及消息]", "[收到QQ表情]"}:
        return ""
    return text


def _digest_content(role, content, has_text):
    """Reserve room for the speaker's caption before trimming quotes or observations."""
    own = authored_text(content) if role == "user" and has_text != 0 else ""
    if own and len(content) > _LINE_CONTENT_LIMIT:
        marker = "…\n[当前消息]\n"
        room = _LINE_CONTENT_LIMIT - len(marker) - len(own)
        if room > 0 and content.rfind(own) > room:
            return content[:room] + marker + own, False
        return own[:_LINE_CONTENT_LIMIT], False
    return content[:_LINE_CONTENT_LIMIT], role == "user" and not own


def digest_line(message: Message) -> str:
    """The exact line counted by the sampler and presented to the briefing model."""
    role = "背景（无本人正文）" if getattr(message, "is_reference", False) else message.role
    return (f"#{getattr(message, 'source_id', None) or '-'} [{message.timestamp}] "
            f"{role}[user_id={message.sender_id or '-'}, name={message.name or '-'}]: {message.content}")


class DigestRepository:
    def __init__(self, get_db: Callable[[], Awaitable[aiosqlite.Connection]],
                 write_lock: asyncio.Lock, rollback, is_locked):
        self._get_db = get_db
        self._write_lock = write_lock
        self._rollback_safely = rollback
        self._is_database_locked_error = is_locked

    async def get_digest_messages(
        self, session_id: str, start: datetime, end: datetime, *, minimum_users: int = 0,
    ) -> tuple[List[Message], int]:
        """Read original messages for a fixed schedule window, independent of compression."""
        db = await self._get_db()
        where = ("session_id=? AND timestamp>=? AND timestamp<? AND is_thinking=0 "
                 "AND role IN ('user','assistant') AND content NOT LIKE '【每日群聊简报】%' "
                 "AND content NOT LIKE '【每日新闻播报】%'")
        params = (session_id, start.isoformat(), end.isoformat())
        async with db.execute(f"SELECT COUNT(*) FROM messages_detail WHERE {where} AND role='user'", params) as cursor:
            total_users = (await cursor.fetchone())[0]
        if total_users < minimum_users:
            return [], total_users
        # Count a newline on every row, including the last one (refunded here).
        remaining = max(1, int(config.briefing_context_max_chars)) + 1
        buckets = defaultdict(deque)
        buffered = defaultdict(int)
        async with db.execute(
            f"SELECT id,role,name,sender_id,content,timestamp,json_extract(interaction_json,'$.has_authored_text') "
            f"FROM messages_detail "
            f"WHERE {where} ORDER BY timestamp,id", params
        ) as cursor:
            async for source_id, role, name, sender_id, content, timestamp, has_text in cursor:
                slot = (datetime.fromisoformat(timestamp) - start) // timedelta(minutes=15)
                if buffered[slot] >= remaining:
                    continue
                content, background = _digest_content(role, content, has_text)
                msg = Message(role=role, name=name, sender_id=sender_id, content=content,
                              timestamp=timestamp, source_id=source_id, is_reference=background)
                size = len(digest_line(msg)) + 1
                if size <= remaining:
                    buckets[slot].append((size, msg))
                    buffered[slot] += size

        # Share the budget by hour, then across its active quarters. Start at
        # different points each day and take adjacent lines from each exchange.
        # Retries must see the same sample when the input hasn't changed.
        rng = random.Random(f"{session_id}/{start.isoformat()}")
        slots = list(buckets)
        rng.shuffle(slots)
        for queue in buckets.values():
            queue.rotate(-rng.randrange(len(queue)))
        hours = defaultdict(int)
        used = dict.fromkeys(slots, 0)
        messages = []
        while used:
            slot = min(used, key=lambda i: (hours[i // 4], used[i]))
            size, msg = buckets[slot].popleft()
            if size <= remaining:
                messages.append(msg)
                hours[slot // 4] += size
                used[slot] += size
                remaining -= size
            if not buckets[slot]:
                del used[slot]
            if not remaining:
                break
        messages.sort(key=lambda msg: (msg.timestamp, msg.source_id))
        return messages, int(total_users)


    async def briefing_activity(self, session_id: str, end: datetime) -> list[dict]:
        """Count seven calendar dates up to the scheduled briefing, exclusive."""
        last_day = (end - timedelta(microseconds=1)).date()
        start = last_day - timedelta(days=6)
        db = await self._get_db()
        async with db.execute("""
            WITH counts AS (
                SELECT substr(timestamp, 1, 10) AS day, sender_id, COUNT(*) AS count
                FROM messages_detail
                WHERE session_id=? AND timestamp>=? AND timestamp<?
                  AND role='user' AND sender_id>0 AND COALESCE(is_thinking, 0)=0
                GROUP BY day, sender_id
            ), ranked AS (
                SELECT day, sender_id, count, SUM(count) OVER(PARTITION BY day) AS total,
                       ROW_NUMBER() OVER(PARTITION BY day ORDER BY count DESC, sender_id) AS rank
                FROM counts
            )
            SELECT day, total, sender_id, count FROM ranked WHERE rank=1
        """, (session_id, start.isoformat(), end.isoformat())) as cursor:
            counted = {day: (total, user_id, count) for day, total, user_id, count in await cursor.fetchall()}
        result = []
        for index in range(7):
            day = (start + timedelta(days=index)).isoformat()
            total, user_id, count = counted.get(day, (0, None, 0))
            result.append({"date": day, "total": total, "leader_id": user_id, "leader_count": count})
        return result

    async def recent_news_urls(self, group_id: int, since: datetime) -> set[str]:
        db = await self._get_db()
        urls = set()
        async with db.execute(
            "SELECT payload_json FROM news_broadcasts WHERE group_id=? AND broadcast_at>=? AND sent_as!='skipped_no_news'",
            (group_id, since.isoformat()),
        ) as cursor:
            async for (payload_json,) in cursor:
                try:
                    urls.update(str(item.get("url") or "").rstrip("/").lower()
                                for item in json.loads(payload_json).get("items", []))
                except (ValueError, AttributeError, TypeError):
                    continue
        return urls


    async def save_published_briefing(
        self,
        group_id: int,
        card_data: dict,
        *,
        sent_as: str,
        published_at: Optional[datetime] = None,
        briefing_date: date | str | None = None,
    ) -> None:
        """保存结构化简报及投递结果。只有确认送达的简报供新闻播报使用。"""
        published_at = published_at or datetime.now()
        if isinstance(briefing_date, date):
            briefing_date_value = briefing_date.isoformat()
        elif briefing_date:
            briefing_date_value = str(briefing_date)
        else:
            briefing_date_value = published_at.date().isoformat()
        card_json = json.dumps(card_data, ensure_ascii=False)
        db = await self._get_db()
        for attempt in range(SQLITE_WRITE_RETRIES):
            async with measured_write_lock(self._write_lock, "memory.save_published_briefing"):
                try:
                    await db.execute(
                        """
                        INSERT INTO daily_briefings (
                            group_id, briefing_date, card_json, sent_as, published_at
                        ) VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(group_id, briefing_date) DO UPDATE SET
                            card_json = excluded.card_json,
                            sent_as = excluded.sent_as,
                            published_at = excluded.published_at
                        """,
                        (
                            int(group_id),
                            briefing_date_value,
                            card_json,
                            sent_as,
                            published_at.isoformat(),
                        ),
                    )
                    await db.commit()
                    return
                except aiosqlite.OperationalError as error:
                    await self._rollback_safely(db)
                    if not self._is_database_locked_error(error) or attempt >= SQLITE_WRITE_RETRIES - 1:
                        raise
                except BaseException:
                    await self._rollback_safely(db)
                    raise
            await asyncio.sleep(SQLITE_WRITE_RETRY_BASE_DELAY * (attempt + 1))


    async def has_published_briefing_for_date(
        self,
        group_id: int,
        briefing_date: date | str,
    ) -> bool:
        """判断某群某个业务日期的简报是否已经成功发布。"""
        date_value = briefing_date.isoformat() if isinstance(briefing_date, date) else str(briefing_date)
        db = await self._get_db()
        async with db.execute(
            "SELECT 1 FROM daily_briefings WHERE group_id = ? AND briefing_date = ? "
            "AND sent_as IN ('image', 'text') LIMIT 1",
            (int(group_id), date_value),
        ) as cursor:
            return await cursor.fetchone() is not None


    async def has_pending_briefing_for_news(self, *, published_after: datetime, now: Optional[datetime] = None) -> bool:
        """快速判断是否存在尚未播报的近期简报，供补偿任务避免空轮询。"""
        db = await self._get_db()
        async with db.execute(
            """
            SELECT 1
            FROM daily_briefings AS b
            LEFT JOIN news_broadcasts AS n ON n.briefing_id = b.id
            WHERE b.published_at >= ?
              AND b.sent_as IN ('image', 'text')
              AND b.id = (SELECT id FROM daily_briefings WHERE group_id=b.group_id
                          AND sent_as IN ('image', 'text') ORDER BY published_at DESC, id DESC LIMIT 1)
              AND (n.id IS NULL OR n.sent_as = 'skipped_no_news'
                   OR (n.sent_as = 'retry_pending' AND json_extract(n.payload_json, '$.retry_at') <= ?))
            LIMIT 1
            """,
            (published_after.isoformat(), (now or datetime.now()).isoformat()),
        ) as cursor:
            return await cursor.fetchone() is not None


    async def get_pending_briefing_for_news(
        self,
        group_id: int,
        *,
        published_after: datetime,
        now: Optional[datetime] = None,
    ) -> Optional[dict]:
        """获取最近一份尚未用于新闻播报的已发布简报。"""
        db = await self._get_db()
        async with db.execute(
            """
            SELECT b.id, b.group_id, b.briefing_date, b.card_json,
                   b.sent_as, b.published_at, n.payload_json, n.sent_as
            FROM daily_briefings AS b
            LEFT JOIN news_broadcasts AS n ON n.briefing_id = b.id
            WHERE b.group_id = ?
              AND b.published_at >= ?
              AND b.sent_as IN ('image', 'text')
              AND b.id = (SELECT id FROM daily_briefings WHERE group_id=b.group_id
                          AND sent_as IN ('image', 'text') ORDER BY published_at DESC, id DESC LIMIT 1)
              AND (n.id IS NULL OR n.sent_as = 'skipped_no_news'
                   OR (n.sent_as = 'retry_pending' AND json_extract(n.payload_json, '$.retry_at') <= ?))
            ORDER BY b.published_at DESC
            LIMIT 1
            """,
            (int(group_id), published_after.isoformat(), (now or datetime.now()).isoformat()),
        ) as cursor:
            row = await cursor.fetchone()

        if row is None:
            return None
        try:
            card_data = json.loads(row[3])
        except (TypeError, json.JSONDecodeError):
            _log.warning(f"已发布简报 JSON 损坏，跳过: briefing_id={row[0]}")
            return None
        if not isinstance(card_data, dict):
            return None
        return {
            "id": row[0],
            "group_id": row[1],
            "briefing_date": row[2],
            "card_data": card_data,
            "sent_as": row[4],
            "published_at": row[5],
            "news_attempts": int(json.loads(row[6] or "{}").get("attempts", 0)) if row[7] == "retry_pending" else 0,
        }


    async def recent_news_topics(self, group_id: int, *, since: datetime, before: datetime) -> list[str]:
        """Only expose published topic summaries to the news planner, not members or raw chat."""
        db = await self._get_db()
        async with db.execute(
            "SELECT card_json FROM daily_briefings WHERE group_id=? AND published_at>=? "
            "AND published_at<=? AND sent_as IN ('image', 'text') ORDER BY published_at DESC LIMIT 7",
            (int(group_id), since.isoformat(), before.isoformat()),
        ) as cursor:
            rows = await cursor.fetchall()
        topics = []
        for row in rows:
            try:
                card = json.loads(row[0])
            except (TypeError, ValueError):
                continue
            if not isinstance(card, dict):
                continue
            for topic in card.get("topics") or []:
                text = str(topic).strip()[:200]
                if text and text not in topics:
                    topics.append(text)
                if len(topics) >= 16:
                    return topics
        return topics


    async def get_latest_published_briefing(
        self,
        group_id: int,
        *,
        published_after: datetime,
    ) -> Optional[dict]:
        """获取最近一份已发布简报，供 dry-run/人工补跑使用（不受消费记录影响）。"""
        db = await self._get_db()
        async with db.execute(
            """
            SELECT id, group_id, briefing_date, card_json, sent_as, published_at
            FROM daily_briefings
            WHERE group_id = ?
              AND published_at >= ?
              AND sent_as IN ('image', 'text')
            ORDER BY published_at DESC
            LIMIT 1
            """,
            (int(group_id), published_after.isoformat()),
        ) as cursor:
            row = await cursor.fetchone()

        if row is None:
            return None
        try:
            card_data = json.loads(row[3])
        except (TypeError, json.JSONDecodeError):
            _log.warning(f"已发布简报 JSON 损坏，跳过: briefing_id={row[0]}")
            return None
        if not isinstance(card_data, dict):
            return None
        return {
            "id": row[0],
            "group_id": row[1],
            "briefing_date": row[2],
            "card_data": card_data,
            "sent_as": row[4],
            "published_at": row[5],
        }


    async def save_news_broadcast(
        self,
        briefing_id: int,
        group_id: int,
        payload: dict,
        *,
        sent_as: str,
        broadcast_at: Optional[datetime] = None,
    ) -> None:
        """标记某份简报已经生成并发送过新闻播报，避免跨重启重复。"""
        broadcast_at = broadcast_at or datetime.now()
        db = await self._get_db()
        for attempt in range(SQLITE_WRITE_RETRIES):
            async with measured_write_lock(self._write_lock, "memory.save_news_broadcast"):
                try:
                    await db.execute(
                        """
                        INSERT INTO news_broadcasts (
                            briefing_id, group_id, payload_json, sent_as, broadcast_at
                        ) VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(briefing_id) DO UPDATE SET
                            group_id = excluded.group_id,
                            payload_json = excluded.payload_json,
                            sent_as = excluded.sent_as,
                            broadcast_at = excluded.broadcast_at
                        WHERE news_broadcasts.sent_as LIKE 'skipped_%'
                           OR news_broadcasts.sent_as IN ('retry_pending', 'retry_exhausted')
                        """,
                        (
                            int(briefing_id),
                            int(group_id),
                            json.dumps(payload, ensure_ascii=False),
                            sent_as,
                            broadcast_at.isoformat(),
                        ),
                    )
                    await db.commit()
                    return
                except aiosqlite.OperationalError as error:
                    await self._rollback_safely(db)
                    if not self._is_database_locked_error(error) or attempt >= SQLITE_WRITE_RETRIES - 1:
                        raise
                except BaseException:
                    await self._rollback_safely(db)
                    raise
            await asyncio.sleep(SQLITE_WRITE_RETRY_BASE_DELAY * (attempt + 1))
