"""Detect one repeat opportunity per group and uninterrupted run of equal text."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from time import monotonic

from .config import config

WINDOW_SECONDS = 60
MIN_SPEAKERS = 3
COOLDOWN_SECONDS = 600


@dataclass
class _Wave:
    last_seen: float
    speakers: dict[int, float] = field(default_factory=dict)
    checked: bool = False


class RepeatManager:
    def __init__(self) -> None:
        self._waves: OrderedDict[tuple[int, str], _Wave] = OrderedDict()
        self._group_cooldown_until: dict[int, float] = {}

    def is_candidate(self, group_id: int, text: str, user_id: int) -> bool:
        """Qualify on distinct recent speakers, then wait for a full gap before rearming."""
        cleaned = text.strip()
        if not config.enable_group_repeat or not cleaned or not user_id:
            return False

        now = monotonic()
        cutoff = now - WINDOW_SECONDS
        # Keep last-seen order, including for a group that has since gone quiet.
        while self._waves and next(iter(self._waves.values())).last_seen < cutoff:
            self._waves.popitem(last=False)

        key = group_id, cleaned
        wave = self._waves.pop(key, None) or _Wave(now)
        wave.last_seen = now
        self._waves[key] = wave
        if wave.checked:
            return False

        wave.speakers = {uid: at for uid, at in wave.speakers.items() if at >= cutoff}
        wave.speakers[user_id] = now
        if len(wave.speakers) < MIN_SPEAKERS:
            return False

        if now < self._group_cooldown_until.get(group_id, 0):
            wave.checked = True
            return False
        return True

    def mark_checked(self, group_id: int, text: str) -> None:
        """Commit only after the background turn has acquired the group lock."""
        if wave := self._waves.get((group_id, text.strip())):
            wave.checked = True

    def mark_attempted(self, group_id: int) -> None:
        self._group_cooldown_until[group_id] = monotonic() + COOLDOWN_SECONDS


repeat_manager = RepeatManager()
