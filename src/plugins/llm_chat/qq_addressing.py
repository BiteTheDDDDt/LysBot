"""QQ message addressing from events and verified group membership."""
from dataclasses import dataclass, field
import json
import re
import unicodedata

from nonebot.adapters.onebot.v11 import Message, MessageSegment

from src.onebot_accounts import group_bot_ids


MENTION_SLOT = re.compile(r"⟦at[0-9]+⟧")
ADDRESSING_GUIDE = (
    "reply_to_message_id 引用所回应的发言，audience_user_ids 指正文受众，mention_user_ids 指需 @ 的人，可省略。"
    "结合原话和原生 @ 分清任务交给谁，被引用或提及的人可只是背景。"
    "请你转交任务时正文直接交代原任务，handoff_user_ids 填接手人账号数组，系统定向并 @。"
    "要求你先做再发给别人时按普通答复规划。"
)


@dataclass(frozen=True)
class MessageTarget:
    message_id: int | None
    user_id: int
    text: str
    names: tuple[str, ...] = ()
    origin: str = field(default="recent", compare=False)
    quoted_message_id: int | None = field(default=None, compare=False)
    quoted_user_id: int | None = field(default=None, compare=False)
    mentioned_user_ids: tuple[int, ...] = field(default=(), compare=False)
    source_id: int | None = field(default=None, compare=False)

    def as_candidate(self, *, allow_reply: bool = True) -> dict:
        return {"message_id": self.message_id if allow_reply else None,
                "user_id": self.user_id, "names": self.names, "origin": self.origin,
                "quoted_message_id": self.quoted_message_id if allow_reply else None, "text": self.text[:180],
                **({"quoted_user_id": self.quoted_user_id} if self.quoted_user_id else {}),
                **({"mentioned_user_ids": self.mentioned_user_ids} if self.mentioned_user_ids else {})}


class MessageIndex:
    """Link a stored message to its QQ event only when this prompt includes it."""

    def __init__(self, candidates, *, allow_reply=True):
        self.candidates = candidates
        self.allow_reply = allow_reply
        self.ids = {row.source_id: row.message_id for row in candidates
                    if allow_reply and row.source_id is not None and row.message_id is not None}
        self.visible = set()

    def record(self, message):
        mid = self.ids.get(getattr(message, "source_id", None))
        if mid is not None:
            self.visible.add(mid)
        return mid

    def prompt(self):
        single = sum(row.origin == "current" for row in self.candidates) == 1
        rows = []
        for row in self.candidates:
            data = row.as_candidate(allow_reply=self.allow_reply)
            linked = data["message_id"] in self.visible or (single and row.origin == "current")
            fields = [data["message_id"], row.user_id, row.origin]
            # Only include information the timeline/current request doesn't supply.
            extra = {k: v for k, v in data.items() if k not in ("origin", "user_id", "message_id")
                     and v and not (linked and k == "text")}
            if data["message_id"] in self.visible and len(row.names) <= 1:
                extra.pop("names", None)
            if extra:
                fields.append(extra)
            rows.append(fields)
        return "QQ候选 [message_id,user_id,origin,可选补充]，原话见同编号历史或本轮消息。\n" + json.dumps(
            rows, ensure_ascii=False, separators=(",", ":"))


@dataclass
class QQAddressing:
    reply_to: int | None = None
    mention: int | None = None
    additional_mentions: tuple[int, ...] = ()
    audience: tuple[int, ...] = ()
    candidates: tuple[MessageTarget, ...] = field(default=(), repr=False, compare=False)
    bot_self_id: str = field(default="", repr=False, compare=False)
    allow_reply: bool = field(default=True, repr=False, compare=False)
    handoff: tuple[int, ...] = ()

    def is_bot_user(self, user_id: int) -> bool:
        return str(user_id) in group_bot_ids(self.bot_self_id)

    def simple_destination(self, targets: tuple[MessageTarget, ...]) -> bool:
        """An @ to either bot or a native reply to the current speaker adds no new audience."""
        if self.mentions or self.handoff:
            return False
        speakers = [row for row in targets if row.origin != "mentioned" or not self.is_bot_user(row.user_id)]
        if not speakers:
            return self.reply_to is None and not self.audience
        if len(speakers) != 1 or speakers[0].origin != "current":
            return False
        row = speakers[0]
        return (row.quoted_message_id is None and row.quoted_user_id is None
                and all(self.is_bot_user(uid) for uid in row.mentioned_user_ids)
                and self.reply_to in (None, row.message_id)
                and self.audience in ((), (row.user_id,)))

    @property
    def mentions(self) -> tuple[int, ...]:
        return ((self.mention,) if self.mention is not None else ()) + self.additional_mentions

    def as_payload(self) -> dict:
        return {"audience_user_ids": list(self.audience),
                "reply_to_message_id": self.reply_to, "mention_user_ids": list(self.mentions),
                **({"handoff_user_ids": list(self.handoff)} if self.handoff else {})}

    def system_hint(self) -> str:
        return "暂定送达（空受众面向群体）\n" + json.dumps(self.as_payload(), separators=(",", ":"))

    def mention_slots(self) -> dict[str, int]:
        return {f"⟦at{index}⟧": user_id for index, user_id in enumerate(self.mentions, 1)}

    def _display_names(self) -> dict[int, str]:
        return {row.user_id: row.names[0] for row in self.candidates if row.names and row.names[0]}

    def rendering_hint(self, *, allow_inline: bool = True) -> str:
        """Describe who hears the prose without passing QQ routing fields to chat."""
        hint = "写群聊正文，从要说的话开始；系统会添加规划好的引用和 @。"
        if self.audience:
            names = self._display_names()
            audience = [names[user_id] for user_id in self.audience if user_id in names]
            if audience:
                hint += "已知收话人的称呼（资料）：" + json.dumps(audience, ensure_ascii=False) + "。"
            hint += "正文直接对这些收话人说。"
        else:
            hint += "这句面向群里正在聊的话题；QQ 引用只标记接的是哪句。"
        if self.handoff:
            hint += "把交接中的任务直接交代给收话人。"
        if self.mentions and allow_inline:
            names = self._display_names()
            slots = {marker: names.get(user_id, f"第{index}位待通知的对象")
                     for index, (marker, user_id) in enumerate(self.mention_slots().items(), 1)}
            hint += ("下面的占位符对应规划好的原生 @。直接把占位符写在你想 @ 对方的位置，"
                     "例如把‘让某人来讲’写成‘那就让⟦at1⟧来讲’。同一占位符用一次，省略时系统会在开头 @。"
                     "保留占位符原样，无需另写 @昵称。可用占位符（资料）："
                     + json.dumps(slots, ensure_ascii=False))
        return hint

    def add_verified_member(self, user_id: int, *names: str) -> None:
        names = tuple(name for name in names if name)
        target = MessageTarget(None, user_id, names[0] if names else "群成员", names, "verified_member")
        if not self.is_bot_user(user_id) and target not in self.candidates:
            self.candidates += (target,)

    def strip_repeated_mentions(self, text: str) -> str:
        """Drop leading textual @s that duplicate native mentions in this turn."""
        if not self.mentions or not (text or "").lstrip().startswith(("@", "＠")):
            return text
        names = {str(user_id) for user_id in self.mentions}
        for target in self.candidates:
            if target.user_id not in self.mentions:
                continue
            for name in target.names:
                alias = name.strip()
                names.add(alias)
                # The renderer sometimes leaves off a decorative final emoji.
                while alias and unicodedata.category(alias[-1]) in {"So", "Mn", "Sk", "Cf"}:
                    alias = alias[:-1].rstrip()
                names.add(alias)
        alternatives = "|".join(re.escape(name) for name in sorted(names - {""}, key=lambda name: (-len(name), name)))
        prefix = re.compile(rf"^\s*[@＠](?:{alternatives})(?=$|[\s,，:：、])[\s,，:：、]*", re.IGNORECASE)
        body = text
        while match := prefix.match(body):
            body = body[match.end():]
        return body if body.strip() else text

    def revise(self, payload: dict) -> None:
        """Refine this turn's shared delivery object before any media is sent."""
        if not isinstance(payload, dict):
            return
        inherited = self.as_payload()
        if self.handoff and "handoff_user_ids" in payload:
            inherited = {"reply_to_message_id": self.reply_to}
        merged = {**inherited, **payload}
        updated = select_addressing(merged, list(self.candidates),
                                    bot_self_id=self.bot_self_id, allow_reply=self.allow_reply)
        self.reply_to, self.mention = updated.reply_to, updated.mention
        self.additional_mentions, self.audience = updated.additional_mentions, updated.audience
        self.handoff = updated.handoff

    def prefix(self, *, include_reply: bool = True, skip_mentions: frozenset[int] = frozenset()) -> Message:
        message = Message()
        if include_reply and self.reply_to is not None:
            message.append(MessageSegment.reply(self.reply_to))
        for user_id in self.mentions:
            if user_id in skip_mentions:
                continue
            message.append(MessageSegment.at(user_id))
            message.append(MessageSegment.text(" "))
        return message

    def text(self, value: str, *, first: bool = True) -> Message | str:
        prefix = self.prefix() if first else Message()
        if prefix or "[CQ:" in value:
            return prefix + MessageSegment.text(value)
        return value


    def place_text(self, value: str, *, first: bool, reserved: frozenset[int],
                   mentioned: set[int]) -> tuple[str, Message | str]:
        """Resolve approved markers into QQ segments and keep readable text for memory."""
        slots = self.mention_slots()
        if not slots or not MENTION_SLOT.search(value):
            prefix = self.prefix(skip_mentions=reserved) if first else Message()
            return value, prefix + MessageSegment.text(value) if prefix or "[CQ:" in value else value

        message = self.prefix(skip_mentions=reserved) if first else Message()
        names = self._display_names()
        plain = []
        offset = 0
        for match in MENTION_SLOT.finditer(value):
            before = value[offset:match.start()]
            if before:
                message.append(MessageSegment.text(before))
                plain.append(before)
            user_id = slots.get(match[0])
            if user_id is not None:
                if user_id in mentioned:
                    name = names.get(user_id, "对方")
                    message.append(MessageSegment.text(name))
                    plain.append(name)
                else:
                    message.append(MessageSegment.at(user_id))
                    mentioned.add(user_id)
                    plain.append("@" + names.get(user_id, str(user_id)))
            offset = match.end()
        if offset < len(value):
            message.append(MessageSegment.text(value[offset:]))
            plain.append(value[offset:])
        return "".join(plain), message


def addressing_schema_properties() -> dict:
    return {
        "reply_to_message_id": {"type": ["integer", "string", "null"]},
        **{
            field: {"type": ["array", "null"], "items": {"type": ["integer", "string"]}}
            for field in ("audience_user_ids", "mention_user_ids", "handoff_user_ids")
        },
    }


def select_addressing(payload: dict, candidates: list[MessageTarget], *, bot_self_id: str,
                      allow_reply: bool) -> QQAddressing:
    bot_ids = group_bot_ids(bot_self_id)
    quoted = None
    if allow_reply:
        quoted = next((row for row in candidates if row.message_id is not None
                       and str(row.message_id) == str(payload.get("reply_to_message_id"))), None)
    def user_ids(value):
        if not isinstance(value, list):
            return ()
        allowed = {str(row.user_id): row.user_id for row in candidates
                   if row.user_id > 0 and str(row.user_id) not in bot_ids}
        return tuple(dict.fromkeys(allowed[str(item)] for item in value if str(item) in allowed))

    audience = user_ids(payload.get("audience_user_ids", []))
    handoff = user_ids(payload.get("handoff_user_ids"))
    if quoted and str(quoted.user_id) in bot_ids:
        replies = [row for row in candidates if row.origin == "current" and row.message_id is not None
                   and row.quoted_message_id == quoted.message_id]
        if replies:
            # A reply to our prior message supplies that message as background.
            # Anchor the new reply to the participant's actual message instead.
            matching = [row for row in replies if row.user_id in audience]
            choices = matching or replies
            quoted = choices[0] if len(choices) == 1 else None
    if handoff and quoted and quoted.user_id in handoff:
        quoted = None
    mentions = handoff or user_ids(payload.get("mention_user_ids", [payload.get("mention_user_id")]))
    mentions = tuple(user for user in mentions if not quoted or quoted.user_id != user)
    return QQAddressing(reply_to=quoted.message_id if quoted else None,
                        mention=mentions[0] if mentions else None,
                        additional_mentions=mentions[1:], audience=handoff or audience,
                        handoff=handoff,
                        candidates=tuple(candidates), bot_self_id=bot_self_id, allow_reply=allow_reply)
