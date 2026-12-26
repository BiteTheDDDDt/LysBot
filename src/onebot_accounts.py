"""Account ownership for a single-process OneBot deployment."""

import asyncio
import json
import os
import time
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path

from nonebot import get_bots, logger
from nonebot.adapters.onebot.v11 import Adapter, Bot, Event, MessageEvent
from nonebot.exception import IgnoredException
from nonebot.message import event_preprocessor

from .group_speech import GroupSpeech
from .onebot_receipts import has_message_receipt, is_definite_send_failure
from .qq_official import (
    qq_official_channel_enabled,
    qq_official_virtual_ids_allowed,
)


_event_group = ContextVar("onebot_event_group", default=None)
_sending_account_alert = ContextVar("sending_account_alert", default=False)


class AccountStatus(StrEnum):
    UNKNOWN = "unknown"
    ONLINE = "online"
    OFFLINE = "offline"
    DEGRADED = "degraded"
    BLOCKED = "blocked"


@dataclass(frozen=True, eq=False)
class AccountSession:
    bot: Bot | None
    status: AccountStatus


async def probe_status(bot):
    try:
        async with asyncio.timeout(3):
            result = await bot.get_status()
    except Exception:
        return AccountStatus.UNKNOWN
    if isinstance(result, dict):
        if result.get("online") is False:
            return AccountStatus.OFFLINE
        if result.get("online") is True:
            return AccountStatus.DEGRADED if result.get("good") is False else AccountStatus.ONLINE
    return AccountStatus.UNKNOWN


class Accounts:
    def __init__(self, primary, standby, path):
        self.primary, self.standby, self.path = primary, standby, path
        self.enabled = bool(primary or standby)
        if self.enabled and (not primary.isdecimal() or not standby.isdecimal() or primary == standby):
            raise ValueError("Configure two different numeric ONEBOT_PRIMARY_QQ and ONEBOT_STANDBY_QQ")
        self.active = primary
        self.groups = set()
        self.memberships = {}
        self._sessions: dict[str, AccountSession] = {}
        self.gateway_versions: dict[str, str] = {}
        self._observe_lock = asyncio.Lock()
        self.connections_changed = asyncio.Event()
        self.cutover = 0
        self.pending = []
        self.last_notice = {}
        self.down_since = None
        self.next_refresh = 0
        self.served = set()
        self.outage_reported = False
        self.speech: dict[str, GroupSpeech] = {}
        self._speech_refresh = {}
        self._speech_locks = {}
        self.on_group_muted = None
        if path.exists():
            state = json.loads(path.read_text(encoding="utf-8"))
            self.speech = {key: GroupSpeech(**row) for key, row in state.get("group_speech", {}).items()}
            for account in state["blocked"]:
                self._sessions[account] = AccountSession(None, AccountStatus.BLOCKED)
            if self.enabled and state["pair"] == [primary, standby]:
                self.active = state["active"]
                self.groups = set(state["groups"])
                self.memberships = {k: set(v) for k, v in state.get("memberships", {}).items()}
                self.cutover = state["cutover"]
                self.pending = state["pending"]
                self.last_notice = state.get("last_notice", {})
                self.served = set(state.get("served", self.groups))
                self.outage_reported = state.get("outage_reported", False)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(
                    pair=[self.primary, self.standby],
                    active=self.active,
                    memberships={k: sorted(v) for k, v in self.memberships.items()},
                    groups=sorted(self.groups),
                    blocked=sorted(self.blocked),
                    cutover=self.cutover,
                    pending=self.pending,
                    last_notice=self.last_notice,
                    served=sorted(self.served),
                    outage_reported=self.outage_reported,
                    group_speech={key: asdict(value) for key, value in self.speech.items()},
                ),
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def notice(self, message):
        logger.warning(message)
        self.pending.append(message)
        self.save()

    @property
    def blocked(self):
        return {key for key, session in self._sessions.items() if session.status == AccountStatus.BLOCKED}

    def statuses(self):
        accounts = (self.primary, self.standby) if self.enabled else self._sessions
        return {key: self.status(key) for key in accounts}

    def status(self, account):
        session = self._sessions.get(account)
        return session.status if session else AccountStatus.UNKNOWN

    def connection_opened(self, bot):
        self.gateway_versions.pop(bot.self_id, None)
        status = AccountStatus.BLOCKED if self.status(bot.self_id) == AccountStatus.BLOCKED else AccountStatus.UNKNOWN
        self._sessions[bot.self_id] = AccountSession(bot, status)
        self.connections_changed.set()

    def connection_closed(self, bot):
        session = self._sessions.get(bot.self_id)
        if session and session.bot is bot:
            self.gateway_versions.pop(bot.self_id, None)
            status = AccountStatus.BLOCKED if session.status == AccountStatus.BLOCKED else AccountStatus.OFFLINE
            self._sessions[bot.self_id] = AccountSession(None, status)
            self.connections_changed.set()

    def session_offline(self, bot):
        session = self._sessions.get(bot.self_id)
        if session and session.bot is bot and session.status != AccountStatus.BLOCKED:
            self._sessions[bot.self_id] = AccountSession(bot, AccountStatus.OFFLINE)

    def forced_offline(self, account):
        if self.enabled and account not in (self.primary, self.standby):
            return
        session = self._sessions.get(account)
        if self.status(account) != AccountStatus.BLOCKED:
            self._sessions[account] = AccountSession(session.bot if session else None, AccountStatus.BLOCKED)
            self.connections_changed.set()
            message = f"QQ {account} 收到平台强制下线通知，已暂停该账号的群、私聊及后台业务。"
            if self.enabled:
                self.notice(message)
            else:
                logger.warning(message)
                self.save()

    def owns(self, account, group=None):
        if self.status(account) == AccountStatus.BLOCKED:
            return False
        if not self.enabled:
            return True
        if self.status(self.active) == AccountStatus.BLOCKED:
            return False
        if group is not None and self.active in self.memberships:
            gid = int(group)
            if gid in self.memberships[self.active]:
                return account == self.active
            other = self.standby if self.active == self.primary else self.primary
            if gid in self.memberships.get(other, ()):
                return account == other
        return account == self.active and (not self.cutover or group is None or int(group) in self.served)

    def is_current(self, bot):
        session = self._sessions.get(bot.self_id)
        return bool(session and session.bot is bot)

    def is_online(self, bot):
        session = self._sessions.get(bot.self_id)
        return bool(session and session.bot is bot and session.status == AccountStatus.ONLINE)

    def can_serve(self, bot, group=None):
        return self.is_online(bot) and self.owns(bot.self_id, group)

    def group_speech(self, group):
        for key in self._sessions:
            if self.owns(key, group) and (state := self.speech.get(f"{key}:{group}")):
                return state
        return GroupSpeech()

    def _set_speech(self, account, group, state):
        key = f"{account}:{group}"
        previous = self.speech.get(key, GroupSpeech())
        if previous == state:
            return
        self.speech[key] = state
        now = int(time.time())
        if self.owns(account, group) and state.muted(now) and not previous.muted(now) and self.on_group_muted:
            self.on_group_muted(group)
        self.save()

    def group_notice(self, bot, event):
        if not self.is_current(bot):
            return
        identities = (self.primary, self.standby) if self.enabled else (bot.self_id,)
        if bot.self_id not in identities:
            return
        group = event.group_id
        for account in identities:
            if event.user_id and str(event.user_id) != account:
                continue
            previous = self.speech.get(f"{account}:{group}", GroupSpeech())
            if event.notice_type == "group_admin":
                updated = replace(previous, role="admin" if event.sub_type == "set" else "member")
            else:
                updated = previous.notice(event)
            self._set_speech(account, group, updated)

    async def refresh_speech(self, bot, group):
        """Reconcile once on first use after (re)connection. Coalesce concurrent arrivals."""
        key = f"{bot.self_id}:{group}"
        if not self.can_serve(bot, group):
            return
        if time.monotonic() < self._speech_refresh.get(key, 0):
            return
        async with self._speech_locks.setdefault(key, asyncio.Lock()):
            if time.monotonic() < self._speech_refresh.get(key, 0):
                return
            previous = self.speech.get(key)
            official_channel = qq_official_channel_enabled()
            virtual_ids_allowed = qq_official_virtual_ids_allowed()

            async def read(action, **params):
                try:
                    result = await action(group_id=group, no_cache=True, _timeout=5, **params)
                    if isinstance(result, dict) and str(result.get("group_id", group)) == str(group):
                        return result
                except Exception as exc:
                    logger.warning(f"群发言状态刷新失败: {type(exc).__name__}")
                return {}

            if official_channel:
                info = await read(bot.get_group_info)
                member = (
                    await read(bot.get_group_member_info, user_id=int(bot.self_id))
                    if virtual_ids_allowed else {}
                )
            else:
                member, info = await asyncio.gather(
                    read(bot.get_group_member_info, user_id=int(bot.self_id)), read(bot.get_group_info),
                )
            if not self.can_serve(bot, group) or self.speech.get(key) is not previous:
                return  # A newer notice or another connection won the race.
            if str(member.get("user_id")) != bot.self_id:
                member = {}
            now = int(time.time())
            state = (previous or GroupSpeech()).reconcile(member, info, now)
            self._set_speech(bot.self_id, group, state)
            if official_channel:
                needs_retry = not info or (virtual_ids_allowed and not member)
                self._speech_refresh[key] = time.monotonic() + 300 if needs_retry else float("inf")
            else:
                self._speech_refresh[key] = float("inf") if member and info else time.monotonic() + 60

    async def observe(self, bots, now):
        async with self._observe_lock:
            await asyncio.gather(*(self._probe(bot) for bot in bots.values()))
            if self.enabled:
                await self._update_route(now)

    async def _probe(self, bot):
        session = self._sessions.get(bot.self_id)
        if session is None or session.bot is not bot or session.status == AccountStatus.BLOCKED:
            return
        status = await probe_status(bot)
        # Connection changes and offline notices supersede an outstanding probe.
        if self._sessions.get(bot.self_id) is session:
            if status == AccountStatus.ONLINE and session.status != status:
                self.next_refresh = 0
                self._speech_refresh = {k: v for k, v in self._speech_refresh.items()
                                        if not k.startswith(f"{bot.self_id}:")}
            self._sessions[bot.self_id] = AccountSession(bot, status)

    async def _memberships(self, account):
        # Routing depends on both accounts. Discard this read if either changes while waiting.
        before = tuple(self._sessions.get(key) for key in (self.primary, self.standby))
        session = self._sessions.get(account)
        if session is None or session.status != AccountStatus.ONLINE:
            return None
        groups = await memberships(session.bot)
        if before == tuple(self._sessions.get(key) for key in (self.primary, self.standby)):
            return groups
        return None

    def _disconnected(self, account):
        session = self._sessions.get(account)
        return session is None or session.status == AccountStatus.OFFLINE

    async def _update_route(self, now):
        if not self.groups and not self.cutover and self._disconnected(self.primary):
            groups = await self._memberships(self.standby)
            if groups:
                self.active = self.standby
                self.groups = self.served = groups
                self.save()
        if now >= self.next_refresh and any(self.status(key) == AccountStatus.ONLINE for key in (self.primary, self.standby)):
            self.next_refresh = now + 60
            changed = False
            for key in (self.primary, self.standby):
                groups = await self._memberships(key)
                if groups is not None and self.memberships.get(key) != groups:
                    self.memberships[key] = groups
                    changed = True
            if not self.cutover and self.active in self.memberships and self.groups != self.memberships[self.active]:
                self.groups = self.served = self.memberships[self.active]
                changed = True
            if changed:
                self.save()
        other = self.standby if self.active == self.primary else self.primary
        prefer = other == self.primary and self.status(other) == AccountStatus.ONLINE
        if self._disconnected(self.active):
            if self.down_since is None:
                self.down_since = now
        else:
            self.down_since = None
        due = self.down_since is not None and now - self.down_since >= 90
        if (due or prefer) and self.status(self.active) != AccountStatus.BLOCKED:
            groups = await self._memberships(other)
            if groups and (common := self.memberships.get(self.active, self.groups) & groups):
                previous = self.active
                self.memberships[other] = groups
                self.active = other
                self.served = common
                self.cutover = int(time.time())
                self.down_since = None
                reason = "首选账号就绪" if prefer else f"{previous} 已持续离线 90 秒"
                self.notice(f"{reason}，QQ {other} 已接管群 " + "、".join(map(str, sorted(common))))
        unavailable = self.down_since is not None and now - self.down_since >= 90
        if unavailable and not self.outage_reported:
            self.outage_reported = True
            self.notice(f"QQ {self.active} 离线，暂时没有可接管的账号或共同群。")
        elif self.outage_reported and not unavailable:
            self.outage_reported = False
            self.save()
        if self.pending:
            sender = next(
                (
                    self._sessions[i].bot for i in (self.active, other)
                    if self.status(i) == AccountStatus.ONLINE
                ),
                None,
            )
            if sender is not None:
                await self._send_notice(sender)

    async def _send_notice(self, sender):
        message = self.pending.pop(0)
        retry = self.last_notice.get("status") == "retry_pending" and self.last_notice.get("message") == message
        # Persist a claim before I/O. A restart during the call must never replay an uncertain send.
        self.last_notice = {"message": message, "status": "unconfirmed", "attempted_at": time.time()}
        self.save()
        token = _sending_account_alert.set(True)
        try:
            receipt = await sender.send_private_msg(user_id=int(os.environ["MASTER_QQ"]), message=message, _timeout=5)
            if has_message_receipt(receipt):
                self.last_notice.update(status="sent", message_id=receipt["message_id"])
        except Exception as exc:
            if is_definite_send_failure(exc):
                self.last_notice["status"] = "failed" if retry else "retry_pending"
                if not retry:
                    self.pending.insert(0, message)  # One retry on the next health check.
            self.last_notice["error"] = type(exc).__name__
        finally:
            _sending_account_alert.reset(token)
        if self.last_notice["status"] != "sent":
            logger.warning(f"主备提醒投递状态 {self.last_notice['status']} error={self.last_notice.get('error', '-')}")
        self.save()


async def memberships(bot):
    try:
        items = await bot.get_group_list(no_cache=True, _timeout=4)
        return {int(item["group_id"]) for item in items}
    except Exception as exc:
        logger.warning(f"主备群列表读取失败: {type(exc).__name__}")
        return None


accounts = Accounts(
    os.getenv("ONEBOT_PRIMARY_QQ", ""),
    os.getenv("ONEBOT_STANDBY_QQ", ""),
    Path(os.getenv("LLM_CHAT_DATA_DIR", "data")) / "onebot-accounts.json",
)


def group_bot_ids(self_id):
    """QQ identities that address this service in a group, regardless of who is on duty."""
    current = str(self_id or "")
    pair = (accounts.primary, accounts.standby)
    if accounts.enabled and current in pair:
        return pair
    return (current,) if current else ()


def status_accounts(self_id, group_id=None) -> list[dict]:
    """Read the account monitor's latest state for this conversation without probing QQ."""
    now = int(time.time())
    rows = []
    for key in group_bot_ids(self_id):
        status = accounts.status(key)
        groups = accounts.memberships.get(key)
        speech = accounts.speech.get(f"{key}:{group_id}") if group_id is not None else None
        rows.append({
            "suffix": key[-4:],
            "status": status.value,
            "serving": status == AccountStatus.ONLINE and accounts.owns(key, group_id),
            "member": int(group_id) in groups if group_id is not None and groups is not None else None,
            "muted": bool(speech and speech.muted(now)),
        })
    return rows


def group_service_bots():
    return {key: bot for key, bot in get_bots().items() if accounts.is_online(bot)
            and (not accounts.enabled or key in (accounts.primary, accounts.standby))}


def group_is_muted(group_id):
    return bool(group_id and accounts.group_speech(group_id).muted(int(time.time())))


def group_mute_context(group_id: int) -> str:
    return accounts.group_speech(group_id).context(int(time.time())) if group_id else ""


async def owned_group_lists(bots):
    seen = set()
    for account, bot in bots.items():
        try:
            groups = await bot.get_group_list()
        except Exception as exc:
            logger.warning(f"读取后台任务群列表失败: {type(exc).__name__}")
            continue
        owned = []
        for group in groups:
            gid = group.get("group_id")
            if gid and gid not in seen and accounts.owns(account, gid):
                seen.add(gid)
                await accounts.refresh_speech(bot, int(gid))
                if not group_is_muted(gid):
                    owned.append(group)
        yield bot, owned


def active_bots():
    return {key: bot for key, bot in get_bots().items() if accounts.can_serve(bot)}


def accepts_event(bot, event):
    return accounts.can_serve(bot, getattr(event, "group_id", None)) and (
        not accounts.enabled or (
            getattr(event, "user_id", None) not in (int(accounts.primary), int(accounts.standby))
            and event.time > accounts.cutover
        )
    )


@event_preprocessor
async def account_events(bot: Bot, event: Event):
    if getattr(event, "notice_type", None) in ("group_ban", "group_admin"):
        accounts.group_notice(bot, event)
        if accounts.can_serve(bot, event.group_id):
            return
    elif getattr(event, "notice_type", None) == "bot_offline":
        accounts.forced_offline(bot.self_id)
    elif getattr(event, "notice_type", None) == "bot_status" and getattr(event, "sub_type", None) == "offline":
        accounts.session_offline(bot)
    if event.post_type != "meta_event" and not accepts_event(bot, event):
        raise IgnoredException("event outside service account ownership")
    group = getattr(event, "group_id", None)
    if group and (event.post_type == "message" or getattr(event, "notice_type", None) == "notify"):
        await accounts.refresh_speech(bot, group)
        if not accounts.can_serve(bot, group):
            raise IgnoredException("group ownership changed during permission check")
        if group_is_muted(group):
            if event.post_type == "message":
                event._llm_listen_only = True
            else:
                raise IgnoredException("muted in this group")


class AccountAdapter(Adapter):
    def bot_connect(self, bot):
        super().bot_connect(bot)
        accounts.connection_opened(bot)
        # OneBot constructs Bot directly and resolves native replies before NoneBot preprocessors.
        handle_event = bot.handle_event

        async def handle_scoped_event(event):
            if isinstance(event, MessageEvent) and not accepts_event(bot, event):
                return
            group = getattr(event, "group_id", None)
            token = _event_group.set((bot, group) if group is not None else None)
            try:
                await handle_event(event)
            finally:
                _event_group.reset(token)

        bot.handle_event = handle_scoped_event

    def bot_disconnect(self, bot):
        if self.bots.get(bot.self_id) is bot:
            accounts.connection_closed(bot)
            super().bot_disconnect(bot)

    async def _call_api(self, bot, api, **data):
        if not accounts.is_current(bot):
            raise RuntimeError("action from an expired account connection")
        if api not in {"get_status", "get_login_info", "get_version_info"} and not accounts.can_serve(bot, data.get("group_id")):
            alert = (api == "send_private_msg" and _sending_account_alert.get()
                     and str(data.get("user_id")) == os.getenv("MASTER_QQ"))
            context = _event_group.get()
            group_read = (api in {"get_msg", "get_forward_msg", "get_image"} and context
                          and context[0] is bot and accounts.can_serve(bot, context[1]))
            if not (accounts.is_online(bot) and (api == "get_group_list" or group_read or alert)):
                raise RuntimeError("action outside available service account")
        group = data.get("group_id")
        if group and api != "send_private_msg" and (api.startswith("send_") or api == "group_poke"):
            await accounts.refresh_speech(bot, int(group))
            if not accounts.can_serve(bot, group) or group_is_muted(group):
                raise RuntimeError("group delivery unavailable")
        return await super()._call_api(bot, api, **data)
