"""Deterministic score shared by /jrrp and the conversation tool."""
from datetime import date, datetime, timedelta, timezone
import hashlib


def daily_luck_score(user_id: int, day_index: int | None = None) -> int:
    if day_index is None:
        today = datetime.now(timezone(timedelta(hours=8))).date()
        day_index = (today - date(1970, 1, 1)).days
    seed = f"{user_id}{day_index}42".encode()
    # Keep the original 2bot rounding: JS converts the hash to a binary64 number before modulo.
    return int(float(int(hashlib.sha256(seed).hexdigest(), 16)) % 101)
