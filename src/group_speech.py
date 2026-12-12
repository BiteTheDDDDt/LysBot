"""Group speaking permissions reported by OneBot."""
from dataclasses import dataclass, replace
from datetime import datetime


def mute_until(row: dict) -> int | None:
    """QQ reports a Unix timestamp in seconds. Zero clears a personal mute."""
    value = row.get("shut_up_timestamp")
    if isinstance(value, str) and len(value) <= 10 and value.isdecimal():
        value = int(value)
    return value if type(value) is int and 0 <= value <= 0xFFFFFFFF else None


def all_muted(row: dict) -> bool | None:
    """LL uses -1/0 for group-wide muting. Other adapters may use booleans."""
    value = row.get("group_all_shut")
    if value in (-1, 1, "-1", "1"):
        return True
    if value in (0, "0"):
        return False
    return None


def _when(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp).strftime("%m-%d %H:%M:%S")


@dataclass(frozen=True)
class GroupSpeech:
    """Latest personal restriction and independent group-wide permissions."""

    since: int = 0
    until: int = 0
    operator: int = 0
    lifted: int = 0
    lifted_by: int = 0
    everyone: bool | None = None
    group_changed: int = 0
    role: str = ""

    def muted(self, now: int) -> bool:
        return (self.until > now and not self.lifted) or (
            self.everyone is True and self.role not in ("owner", "admin")
        )

    def notice(self, event) -> "GroupSpeech":
        when = event.time
        ban = event.sub_type == "ban" and event.duration > 0
        if not event.user_id:
            return self if when < self.group_changed else replace(self, everyone=ban, group_changed=when)
        if when < max(self.since, self.lifted):
            return self
        if ban:
            if when == self.lifted:
                return self  # A duplicate from the peer must not undo a same-second lift.
            return replace(self, since=when, until=when + event.duration, operator=event.operator_id,
                           lifted=0, lifted_by=0)
        return replace(self, lifted=when, lifted_by=event.operator_id)

    def reconcile(self, member: dict, group: dict, now: int) -> "GroupSpeech":
        """Missing fields are unknown, never evidence that a restriction ended."""
        state = self
        role = member.get("role")
        if role in ("owner", "admin", "member"):
            state = replace(state, role=role)
        everyone = all_muted(group)
        if everyone is not None and everyone != state.everyone:
            state = replace(state, everyone=everyone)
        until = mute_until(member)
        if until is not None:
            if until > now and (until != self.until or self.lifted):
                state = replace(state, since=0, until=until, operator=0, lifted=0, lifted_by=0)
            elif until <= now < self.until and not self.lifted:
                state = replace(state, lifted=now)
        return state

    def context(self, now: int) -> str:
        lines = []
        if self.everyone:
            lines.append("本群开启了全员禁言" + ("，我有管理权限" if self.role in ("owner", "admin") else ""))
        end = self.lifted or self.until
        if end and now - end < 86400:
            who = f"被 QQ {self.operator} 禁言" if self.operator else "被禁言"
            start = f"于 {_when(self.since)} " if self.since else ""
            text = f"我{start}在本群{who}" if self.until else "我在本群的个人禁言"
            if self.lifted:
                if self.lifted_by:
                    text += f"，{_when(end)} 由 QQ {self.lifted_by} 解除"
                else:
                    text += f"，{_when(end)} 查到已解除"
            elif self.until <= now:
                text += f"，已于 {_when(end)} 到期"
            else:
                text += f"，预计 {_when(end)} 到期"
            lines.append(text)
        return "。".join(lines)
