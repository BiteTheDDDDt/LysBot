"""Bounded, disposable group image descriptions. No raw images, URLs or message metadata."""

import base64
import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing
from io import BytesIO

from PIL import Image, ImageOps

from .logging_setup import general_logger
from .paths import data_path

_PATH = data_path("history.db").with_suffix(".vision.sqlite3")
_MAX_ENTRIES = 4096
_MAX_BYTES = 8192
LIFETIME = 7 * 86400


def cache_key(image: str, session_id: str) -> str:
    from .memes import VISION_PROMPT

    # New parser / preprocessing revisions bump v1. Prompt or routing edits invalidate automatically.
    scope = ["v1", session_id, os.getenv("MODEL_VISION", ""), VISION_PROMPT]
    digest = hashlib.sha256(json.dumps(scope, ensure_ascii=False).encode())
    digest.update(image.encode())
    return digest.hexdigest()


def cacheable(value) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("description"), str)
        and 0 < len(value["description"].strip()) <= _MAX_BYTES
        and type(value.get("is_meme")) is bool
        and type(value.get("random_eligible")) is bool
    )


def read(key: str) -> tuple[float, dict] | None:
    try:
        if not _PATH.is_file():
            return None
        with closing(sqlite3.connect(_PATH.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.3)) as db:
            row = db.execute(
                "SELECT expires, body FROM vision WHERE key=? AND expires>?", (key, time.time())
            ).fetchone()
        if row and isinstance(row[0], (int, float)):
            value = json.loads(row[1])
            if cacheable(value):
                return row[0], value
    except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
        general_logger.warning(f"[vision_cache] 读取失败 type={type(exc).__name__}")
    return None


def write(key: str, expires: float, value: dict) -> None:
    try:
        body = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        if len(body.encode()) > _MAX_BYTES:
            return
        _PATH.parent.mkdir(parents=True, exist_ok=True)
        if os.name == "posix" and not _PATH.exists():
            _PATH.touch(mode=0o600)
        with closing(sqlite3.connect(_PATH, timeout=0.3)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS vision(key TEXT PRIMARY KEY, expires REAL NOT NULL, body TEXT NOT NULL)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS vision_age ON vision(expires)")
            db.execute("INSERT OR REPLACE INTO vision VALUES(?,?,?)", (key, expires, body))
            db.execute("DELETE FROM vision WHERE expires<=?", (time.time(),))
            # Repeated hits cause no writes and don't extend retention.
            db.execute(
                "DELETE FROM vision WHERE rowid IN "
                "(SELECT rowid FROM vision ORDER BY expires DESC, rowid DESC LIMIT -1 OFFSET ?)",
                (_MAX_ENTRIES,),
            )
    except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
        general_logger.warning(f"[vision_cache] 写入失败 type={type(exc).__name__}")


def compact_preview(encoded: str) -> bool:
    """Read only the JPEG header before sharing a recognition cache entry."""
    if not encoded.startswith("/9j/"):
        return False
    try:
        with Image.open(BytesIO(base64.b64decode(encoded[:65536], validate=True)), formats=["JPEG"]) as image:
            short, long = sorted(image.size)
            return long >= 2304 and long <= short * 1.8 and image.mode == "RGB"
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return False


def recognition_copy(encoded: str, *, compact: bool = False) -> str:
    """Reduce oversized JPEGs only. Preserve tall screenshots, animations and all reference originals."""
    try:
        with Image.open(BytesIO(base64.b64decode(encoded, validate=True)), formats=["JPEG"]) as image:
            short, long = sorted(image.size)
            if long < (2304 if compact else 3000) or long > short * 1.8 or image.mode != "RGB":
                return encoded
            target = 1792 if compact else 2304
            image.draft("RGB", tuple(round(side * target / long) for side in image.size))
            image.thumbnail((target, target), Image.Resampling.LANCZOS)
            preview = BytesIO()
            ImageOps.exif_transpose(image).save(preview, "JPEG", quality=90)
            return base64.b64encode(preview.getvalue()).decode("ascii")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return encoded
