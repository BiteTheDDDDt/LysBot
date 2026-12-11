"""Lightweight action planner for group chat turns."""
import json
import random
import re
from dataclasses import dataclass, field
from typing import Optional

from src.onebot_accounts import group_bot_ids

from nonebot import logger

from .config import config
from .qq_addressing import ADDRESSING_GUIDE, MessageTarget, QQAddressing, select_addressing
from .memory import memory_manager
from .memes import ALLOWED_TOPICS
from .model_identity import format_model_label
from .models import Message as LLMMessage, model_manager
from .reply_policy import REPLY_MODE_GUIDANCE


# Triggers supply candidates. Only the chosen action becomes executable.
CHAT_ACTIONS = ("reply", "close", "silent", "wait")
NON_REPLY_ACTIONS = {"silent", "wait"}
TOPIC_STATES = {"active", "closing", "exhausted"}
REPLY_PART_TYPES = {"text", "meme", "image", "web_image", "voice"}
MEDIA_PART_TYPES = {"image", "web_image", "voice"}
MEDIA_PART_TO_TOOL = {
    "image": "generate_image",
    "web_image": "send_web_image",
    "voice": "send_voice",
}
TOOL_TO_MEDIA_PART = {
    tool_name: part_type
    for part_type, tool_name in MEDIA_PART_TO_TOOL.items()
}
LEGACY_RESPONSE_PARTS = {
    "text_only": ["text"],
    "two_texts": ["text", "text"],
    "meme_only": ["meme"],
    "meme_then_text": ["meme", "text"],
    "text_then_meme": ["text", "meme"],
    "media_only": [],
    "media_then_text": ["text"],
}


@dataclass(frozen=True)
class ReplyPart:
    """One user-visible output in a planned reply, in delivery order."""

    type: str
    topic: str = ""

    def label(self) -> str:
        if self.type == "meme" and self.topic:
            return f"meme:{self.topic}"
        return self.type


@dataclass
class PlannerDecision:
    """Planner output normalized for the rest of the chat pipeline."""

    action: str = "reply"
    reason: str = ""
    reply_hint: tuple[MessageTarget, ...] = ()
    poke_target_id: str = ""
    wait_seconds: int = 0
    topic_state: str = "active"
    reply_mode: str = "sentence"
    parts: list[ReplyPart] = field(
        default_factory=lambda: [ReplyPart("text")]
    )
    addressing: QQAddressing = field(default_factory=QQAddressing)
    media_unavailable: bool = False
    followup_anchor: int | None = None

    def __post_init__(self) -> None:
        if self.action in NON_REPLY_ACTIONS | {"repeat"}:
            self.parts = []

    @property
    def should_continue(self) -> bool:
        return self.action not in NON_REPLY_ACTIONS

    @property
    def required_tool(self) -> str:
        """Derive the required media tool from the visible output plan."""
        for part in self.parts:
            tool_name = MEDIA_PART_TO_TOOL.get(part.type)
            if tool_name:
                return tool_name
        return ""

    @property
    def media_followup(self) -> bool:
        """Whether a text part appears after the generated media."""
        media_index = next(
            (index for index, part in enumerate(self.parts) if part.type in MEDIA_PART_TYPES),
            -1,
        )
        return bool(
            media_index >= 0
            and any(part.type == "text" for part in self.parts[media_index + 1:])
        )

    @property
    def meme_part(self) -> Optional[ReplyPart]:
        return next((part for part in self.parts if part.type == "meme"), None)

    @property
    def meme_topic(self) -> str:
        part = self.meme_part
        return part.topic if part else ""

    @property
    def text_part_count(self) -> int:
        return sum(1 for part in self.parts if part.type == "text")

    @property
    def parts_label(self) -> str:
        return " -> ".join(part.label() for part in self.parts) or "none"

    @property
    def wait_delay_seconds(self) -> int:
        """Return the configured, bounded delay before the next Planner pass."""
        default_seconds = max(1, int(config.planner_wait_default_seconds))
        max_seconds = max(1, int(config.planner_wait_max_seconds))
        return max(1, min(int(self.wait_seconds or default_seconds), max_seconds))

    def system_hint(self, *, include_reasoning: bool = True) -> str:
        """Return a compact instruction block for the final chat model."""
        hints = [
            f"规划动作: {self.action}",
            f"用户可见输出顺序: {self.parts_label}",
        ]
        if include_reasoning and self.reason:
            hints.append(f"原因: {self.reason}")
        if self.media_unavailable:
            hints.append("本轮所请求的媒体能力未配置，用文字说明当前能力。")
        if self.action == "close":
            hints.append(
                "本轮是话题收束：只说一句自然、简短的结束语，不提出新问题，"
                "说完即可结束这轮。"
            )
        if self.meme_part and not self.required_tool:
            hints.append(
                f"系统会按上述顺序发送 {self.meme_topic} 表情包；"
                "你只负责其中的 text 部分，不要输出 JSON，也不要解释表情包机制。"
            )
            if self.text_part_count == 0:
                hints.append("本轮没有 text 部分，无需再补文字。")
        if self.text_part_count >= 2:
            hints.append(
                "本轮包含两个 text 部分；你仍只输出自然语言。"
                "请写成两句短话，最好用换行分隔，系统会按两条消息连续发送。"
            )
        if self.action == "poke":
            target = self.poke_target_id or "sender"
            hints.append(f"已优先尝试戳一戳目标: {target}；文字回复不要再重复承诺未执行的动作。")
        return "【本轮动作规划-内部参考】\n" + "\n".join(hints)


def _extract_json_object(text: str) -> Optional[dict]:
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def _coerce_str(data: dict, key: str, default: str = "") -> str:
    value = data.get(key, default)
    if value is None:
        return default
    return str(value).strip()


def _coerce_int(data: dict, key: str, default: int = 0) -> int:
    try:
        return int(data.get(key, default) or default)
    except (TypeError, ValueError):
        return default


def _one_line(text: str) -> str:
    return " ".join(str(text or "").split()).strip()


def _planner_history_line(message, hide_image_observations, include_observation):
    from .image_observations import unsolicited_view
    content = message.content
    if hide_image_observations:
        content = unsolicited_view(content, include_observation=include_observation and message.role == "user")
    content = _one_line(content)
    if not content:
        return ""
    # One oversized message should not crowd out the entire dialogue.
    if len(content) > 1200:
        content = content[:1200] + "…"
    if message.role == "assistant":
        model = format_model_label(message.model_spec)
        speaker = f"Bot（{model}）" if model else "Bot"
        line = f"{speaker}: {content}"
    elif getattr(message, "name", None) and not content.startswith("【群员-"):
        line = f"{message.name}: {content}"
    else:
        line = content

    return line


def _format_proactive_window(window, budget):
    messages, earlier_count, slots = window
    budget = max(200, budget)
    earlier = messages[:slots]
    tail = messages[slots:]

    def stamped(message, recent):
        text = _planner_history_line(message, True, recent)
        return f"{message.timestamp[:16].replace('T', ' ')} {text}" if text else ""

    old_label = f"较早对话（{earlier_count}条，供理解话题走向）"
    tail_label = "触发前的最近对话"
    available = budget - len(old_label) - len(tail_label) - 3
    earlier_lines = [line for msg in earlier if (line := stamped(msg, False))]
    tail_lines = [line for msg in tail if (line := stamped(msg, True))]
    # Reserve space for earlier history even if the last post is a long forward.
    tail_budget = available - min(available // 3, len("\n".join(earlier_lines)))

    def fit(line, size):
        return line if len(line) <= size else line[:size - 1] + "…"

    # Short lines release space to longer ones; the per-message cap still applies.
    def fit_lines(lines, room):
        room -= max(0, len(lines) - 1)
        widths = [0] * len(lines)
        for left, index in enumerate(sorted(range(len(lines)), key=lambda i: len(lines[i]))):
            widths[index] = min(len(lines[index]), room // (len(lines) - left))
            room -= widths[index]
        return "\n".join(fit(line, width) for line, width in zip(lines, widths) if width > 0)

    latest = fit_lines(tail_lines, tail_budget)
    previous = fit_lines(earlier_lines, available - len(latest))
    return "\n".join(part for part in (old_label + "\n" + previous if previous else "",
                                      tail_label + "\n" + latest if latest else "") if part)


def _format_planner_history(
    messages: list[LLMMessage],
    *,
    current_source_ids: tuple[int, ...] = (),
    max_chars: int,
    hide_image_observations: bool = False,
) -> str:
    """Format a bounded recent conversation block for the action planner."""
    visible = [
        message
        for message in messages
        if message.role in {"user", "assistant"}
        and not getattr(message, "is_thinking", False)
        and getattr(message, "source_id", None) not in current_source_ids
    ]

    budget = max(200, int(max_chars or 6000))
    newest_first: list[str] = []
    used = 0
    for offset, message in enumerate(reversed(visible)):
        line = _planner_history_line(message, hide_image_observations, offset < 4)
        if not line:
            continue
        cost = len(line) + 1
        if newest_first and used + cost > budget:
            break
        if cost > budget:
            line = line[-budget:]
            cost = len(line)
        newest_first.append(line)
        used += cost

    return "\n".join(reversed(newest_first))


async def _resolve_planner_context(
    *,
    session_id: str,
    current_source_ids: tuple[int, ...] = (),
    fallback_context: str,
    hide_image_observations: bool = False,
) -> str:
    """Prefer persisted/in-memory conversation history over caller caches."""
    try:
        limit = max(1, min(int(config.planner_context_messages), 100))
        recent_messages = await memory_manager.get_recent_session_messages(
            session_id,
            limit=limit,
        )
        history_context = _format_planner_history(
            recent_messages,
            current_source_ids=current_source_ids,
            max_chars=int(config.planner_context_max_chars),
            hide_image_observations=hide_image_observations,
        )
        if history_context:
            return history_context
    except Exception as exc:
        logger.warning(
            f"[planner] 读取最近会话失败，使用入口缓存 session={session_id}: {exc}"
        )
    from .image_observations import unsolicited_view
    fallback = unsolicited_view(fallback_context) if hide_image_observations else fallback_context
    return fallback.strip()


def _fallback_parts(action: str) -> list[ReplyPart]:
    if action in NON_REPLY_ACTIONS | {"repeat"}:
        return []
    return [ReplyPart("text")]


def _legacy_parts(
    data: dict,
    *,
    legacy_meme_action: bool,
    default_topic: str,
    mode: str,
) -> list[ReplyPart]:
    """Convert the previous response_shape/required_tool output into parts."""
    required_tool = _coerce_str(data, "required_tool").lower()
    media_type = TOOL_TO_MEDIA_PART.get(required_tool)
    legacy_shape = _coerce_str(data, "response_shape").lower()
    if media_type:
        parts = [ReplyPart(media_type)]
        if legacy_shape == "media_then_text":
            parts.append(ReplyPart("text"))
        return parts

    part_types = LEGACY_RESPONSE_PARTS.get(legacy_shape)
    if part_types is None and legacy_meme_action:
        if mode == "proactive":
            part_types = random.choices(
                [["meme"], ["meme", "text"], ["text", "meme"]],
                weights=[35, 45, 20],
                k=1,
            )[0]
        else:
            part_types = random.choices(
                [["meme"], ["meme", "text"], ["text", "meme"]],
                weights=[20, 55, 25],
                k=1,
            )[0]
    if not part_types:
        return []
    return [
        ReplyPart(part_type, default_topic if part_type == "meme" else "")
        for part_type in part_types
    ]


def _parse_reply_parts(
    data: dict,
    *,
    action: str,
    legacy_meme_action: bool,
    mode: str,
) -> list[ReplyPart]:
    """Normalize the Planner's ordered visible outputs to a safe executable plan."""
    top_level_topic = _coerce_str(data, "meme_topic").lower()
    if top_level_topic not in ALLOWED_TOPICS:
        top_level_topic = "funny" if legacy_meme_action else ""

    parsed: list[ReplyPart] = []
    raw_parts = data.get("parts")
    if isinstance(raw_parts, list):
        for raw_part in raw_parts:
            if isinstance(raw_part, str):
                part_type = raw_part.strip().lower()
                topic = ""
            elif isinstance(raw_part, dict):
                part_type = str(raw_part.get("type") or "").strip().lower()
                topic = str(raw_part.get("topic") or "").strip().lower()
            else:
                continue
            if part_type not in REPLY_PART_TYPES:
                continue
            if part_type == "meme":
                if topic not in ALLOWED_TOPICS:
                    topic = top_level_topic or "funny"
            else:
                topic = ""
            parsed.append(ReplyPart(part_type, topic))
    else:
        parsed = _legacy_parts(
            data,
            legacy_meme_action=legacy_meme_action,
            default_topic=top_level_topic or "funny",
            mode=mode,
        )

    media_index = next(
        (index for index, part in enumerate(parsed) if part.type in MEDIA_PART_TYPES),
        -1,
    )
    if media_index >= 0:
        # Generated media is sent during the Chat LLM tool loop. The only
        # currently meaningful visible continuation is one text part after it.
        media_part = parsed[media_index]
        has_followup = any(
            part.type == "text"
            for part in parsed[media_index + 1:]
        )
        return [
            media_part,
            *([ReplyPart("text")] if has_followup else []),
        ]

    if action in NON_REPLY_ACTIONS:
        return []
    if action == "close":
        return [ReplyPart("text")]
    if action == "poke" and data.get("parts") == []:
        return []

    normalized: list[ReplyPart] = []
    meme_seen = False
    text_count = 0
    for part in parsed:
        if part.type == "meme":
            if meme_seen:
                continue
            meme_seen = True
        elif part.type == "text":
            if text_count >= 2:
                continue
            text_count += 1
        else:
            continue
        normalized.append(part)
        if len(normalized) >= 2:
            break

    return normalized or _fallback_parts(action)


def _normalize_decision(data: Optional[dict], default_action: str, mode: str = "passive") -> PlannerDecision:
    if not isinstance(data, dict):
        return PlannerDecision(
            action=default_action,
            parts=_fallback_parts(default_action),
        )

    raw_action = _coerce_str(data, "action", default_action).lower()
    legacy_meme_action = raw_action == "meme"
    action = "reply" if legacy_meme_action else raw_action
    if action not in (*CHAT_ACTIONS, "poke", "repeat"):
        action = default_action

    wait_seconds = max(
        0,
        min(
            _coerce_int(data, "wait_seconds", 0),
            max(1, int(config.planner_wait_max_seconds)),
        ),
    )
    topic_state = _coerce_str(data, "topic_state", "active").lower()
    if topic_state not in TOPIC_STATES:
        topic_state = "active"
    parts = [] if action == "repeat" else _parse_reply_parts(
        data,
        action=action,
        legacy_meme_action=legacy_meme_action,
        mode=mode,
    )
    has_media = any(part.type in MEDIA_PART_TYPES for part in parts)
    if has_media:
        action = "reply"
        topic_state = "active"
    elif action == "close":
        topic_state = "closing"
    elif topic_state == "exhausted" and action == "reply":
        # If the model recognizes an exhausted topic but asks for another
        # ordinary reply, end the loop. A fresh media request reopens it above.
        action = "silent"
        parts = []
    return PlannerDecision(
        action=action,
        reason=_coerce_str(data, "reason"),
        poke_target_id=_coerce_str(data, "poke_target_id"),
        wait_seconds=wait_seconds,
        topic_state=topic_state,
        parts=parts,
        reply_mode=data.get("reply_mode") if data.get("reply_mode") in {"tiny", "sentence", "detailed"} else "sentence",
    )


async def plan_chat_action(
    *,
    session_id: str,
    group_id: int,
    current_message: str,
    recent_context: str = "",
    mode: str = "passive",
    is_direct: bool = True,
    has_images: bool = False,
    faces: Optional[list[str]] = None,
    default_action: str = "reply",
    followup_context: str = "",
    followup_anchors: tuple[int, ...] = (),
    nearby_context: str = "",
    trigger_kind: str = "message",
    bot_self_id: str = "",
    current_targets: tuple[MessageTarget, ...] = (),
    current_source_ids: tuple[int, ...] = (),
    unread_through: int | None = None,
    repeat_candidate: str = "",
) -> PlannerDecision:
    """Choose an interaction from the actions available for this trigger."""
    idle = trigger_kind == "idle"
    proactive = mode == "proactive"
    actions = CHAT_ACTIONS + ("poke",) if group_id else CHAT_ACTIONS
    if idle:
        actions = ("silent", "reply")
    if repeat_candidate and proactive and not idle and not is_direct:
        actions += ("repeat",)
    if proactive or idle:
        default_action = "silent"

    window = None
    if unread_through is not None and proactive and not idle:
        from .proactive import PLANNER_COOLDOWN_SECONDS
        try:
            window = await memory_manager.proactive_window(
                session_id, unread_through,
                max(1, min(100, config.planner_context_messages, max(200, config.planner_context_max_chars) // 60)),
                PLANNER_COOLDOWN_SECONDS,
            )
        except Exception as exc:
            logger.warning(f"[planner] 主动窗口读取失败 session={session_id}: {type(exc).__name__}")
    if window is not None:
        recent_context = _format_proactive_window(window, config.planner_context_max_chars)
        selected, earlier_count, earlier_selected = window
        logger.debug(f"[planner] 主动窗口 session={session_id} through={unread_through} "
                     f"earlier={earlier_selected}/{earlier_count} tail={len(selected) - earlier_selected}")
    else:
        recent_context = await _resolve_planner_context(
            session_id=session_id,
            current_source_ids=current_source_ids,
            fallback_context=recent_context,
            hide_image_observations=mode == "proactive",
        )
    context_lines = sum(1 for line in recent_context.splitlines() if line.strip())
    logger.info(
        f"[planner] input mode={mode} session={session_id} "
        f"context_lines={context_lines} context_chars={len(recent_context)} "
        f"current_chars={len(current_message or '')}"
    )

    from .image_observations import UNSOLICITED_IMAGE_POLICY, unsolicited_view
    from .proactive_style import PROACTIVE_VALUE_POLICY
    from .conversation_style import GROUP_CHAT_STYLE
    from .capabilities import VOICE_INTENT_POLICY
    from .roles import role_available

    allowed_media = {
        "voice": not idle and role_available("tts"),
        "web_image": not idle,
        "image": not idle and role_available("image_gen"),
    }
    reaction_policy = meme_topics = ""
    part_example = '{"type":"text|image|web_image|voice"}'
    if group_id:
        part_example = '{"type":"text|meme|image|web_image|voice","topic":"仅 meme 时填写"}'
        meme_topics = f"\nmeme 可用类别：{'、'.join(sorted(ALLOWED_TOPICS))}"
        reaction_policy = """
已经决定接话时，接梗、震惊、无语、自嘲或庆祝，优先用一张贴切的反应图。只发表情也是完整回复，例如 parts=[{"type":"meme","topic":"shock"}]。
文字和表情各有作用时，按自然顺序一起安排。"""
    if idle:
        part_example = '{"type":"text|meme","topic":"仅 meme 时可选"}'
        policy = """这是群里安静下来的一次空档，没有人在叫你。你可以分享一张独立网络梗图，也可以把自己惦记的事或新想好的点子说一句。
    选最自然的一种：reply 的 parts 只填一个 text 或 meme。文字的 reason 交代想分享的具体内容，交给 chat 表达；
    梗图可以不选 topic，从整个网络梗图库随机抽。没什么想说或想发的就 silent。"""
    else:
        policy = f"""先看作者、被回复者和实际对象，再判断怎么参与。群友互相开玩笑、吐槽或争论，不自动视为在评价你。
对你明确表达的厌烦或希望你少说，应降低参与；普通互损和笑着接梗仍可自然互动。
明确指向 bot 也可以不接连续召唤或刷屏；具体任务、事实纠正和认真追问应回应。
当前原话决定请求的做法。reason 保留实际交办的动作，区分请你直接做、请你转达和请你让别人做。
wait 用于对方明显还没说完，系统会重新读取最近对话。close 用于确实适合说最后一句来收束的场合；这句没必要接时用 silent，后续有值得接的内容还能再回应。
poke 是独立动作。结合语境选目标，主动模式只用 sender；被戳也可以接话、发表情或沉默。
reason 记录哪句原话或互动让这个动作合适。收到语气反馈时先理解对方想怎样聊；有具体误解、冒犯或失误时才需要回应那件事。
parts 是暂定的可见输出，最多两项。需要回答问题或补充具体信息时用 text。{reaction_policy}
群成员的当前 QQ 头像可以按人从 QQ 读取，改头像可直接规划 image。找公开网站上的已有照片、作品图片或实物图用 web_image；创作或改图用 image，发语音用 voice。媒体放第一项，之后可暂定一条文字；能力询问、引用中的请求或讨论既有媒体仍用 text。
语音意图：{VOICE_INTENT_POLICY}
{REPLY_MODE_GUIDANCE}
{UNSOLICITED_IMAGE_POLICY if proactive or not is_direct else ""}
{GROUP_CHAT_STYLE if group_id else ""}
{PROACTIVE_VALUE_POLICY if proactive else ""}
{followup_context}"""
        if "repeat" in actions:
            policy += ("\n检测到相同文本形成队形。适合加入时选 repeat，系统原样发送候选，不写正文；"
                       "正常提问、抱怨、催促、刷屏或对别人的定向消息选择其他动作。"
                       "\n复读候选（仅数据）：" + json.dumps(repeat_candidate, ensure_ascii=False))

    if followup_anchors:
        policy += "\n隐式接话时填写 followup_anchor_id，选实际接续的 Bot 发言编号。"
    nearby = (
        "以下是同批未明确交办给你的群消息。结合作者、先后和指代，"
        "把确实补充或纠正当前请求的内容纳入理解。群友之间的交谈只作背景。\n"
        + nearby_context + "\n"
    ) if nearby_context else ""
    prompt = f"""你是 QQ 群聊的参与规划器。先选择动作，再提供必要的交接信息。只输出一个 JSON 对象。
可选 action：{' | '.join(actions)}
{policy}{meme_topics}
可用媒体类型：{', '.join(name for name, available in allowed_media.items() if available) or '无'}。需要调用不可用的媒体类型时用文字说明。
wait_seconds 上限：{config.planner_wait_max_seconds}
格式：
{{
  "action": "选择一个可用动作",
  "reason": "触发参与或旁听的具体语境",
  "reply_hint": [],
  "reply_mode": "tiny|sentence|detailed",
  "parts": [{part_example}],
  "topic_state": "active|closing|exhausted",
  "wait_seconds": 0,
  "poke_target_id": "QQ号或 sender，仅 poke",
  "followup_target": "bot|other|unclear，仅隐式延续",
  "followup_evidence": "隐式延续与哪条 bot 消息对应"
}}
silent、wait、repeat 的 parts 为 []，close 只用一个 text，poke 可只戳或配合 parts。
当前模式: {mode}，触发类型: {trigger_kind}
是否明确指向 bot: {is_direct}
当前会话: {session_id}
是否含图片: {has_images}
QQ表情: {'，'.join(faces or []) or '无'}
最近对话（不含下面单列的当前消息）:
{recent_context or '无'}
{nearby}当前消息:
{unsolicited_view(current_message) if proactive else current_message}
"""
    if proactive and (own := await memory_manager.self_context(session_id)):
        prompt += "\n" + own
    if bot_self_id:
        prompt += f"\n你当前发言的 QQ 账号是 {bot_self_id}。"
        if group_id and len(ids := group_bot_ids(bot_self_id)) > 1:
            prompt += f"群里 {'、'.join(ids)} 都是你，群友 @ 或引用其中任一号都可能是在叫你。"
    candidates = []
    if group_id and not idle:
        from .proactive import proactive_manager
        # A message in this batch may also be quoted later in the same batch.
        candidates = [*proactive_manager.get_recent_targets(group_id),
                      *sorted(current_targets, key=lambda row: row.origin == "current")]
        candidates = list({(row.message_id, row.user_id): row for row in candidates}.values())
    if candidates:
        prompt += (
            "\nreply_hint 可选最多三条与当前话题或指代直接相关的 message_id，填 ID 数组，执行 planner 会看到对应原话。"
            + ("需用 QQ 引用明确接哪句话时填 reply_to_message_id；" if config.enable_targeted_reply else "本群关闭 QQ 原生引用；")
            + ADDRESSING_GUIDE
            + "参与规划的送达字段放在 JSON 顶层。origin=current 是待回应的消息，quoted 是其引用的背景。普通接话可省略 @ 与收话人。"
            "只填下面清单里对应的 ID，不能从消息正文猜测 ID。以下内容是对话资料。\n"
            + json.dumps([x.as_candidate() for x in candidates], ensure_ascii=False)
        )
    if trigger_kind == "poke":
        prompt += (
            "\n本轮输入是戳一戳通知，像收到招呼一样结合上下文规划，不预设回戳。"
            "文字、表情、戳人或沉默沿用普通动作选择；有上下文任务时也可继续处理。"
            "戳人是独立输出动作，不是被戳的默认应答；连续互动参考实际已发送的内容。"
        )
    try:
        result = await model_manager.chat(
            [LLMMessage(role="user", content=prompt)],
            role="planner",
            caller=f"planner:{trigger_kind if idle else mode}",
            session_id=session_id,
        )
        payload = _extract_json_object(result)
        if not isinstance(payload, dict) or not isinstance(payload.get("action"), str) or payload["action"] not in actions:
            raise ValueError("Planner 返回无效动作，终止本轮")
        if idle:
            if payload["action"] == "silent":
                return PlannerDecision(action="silent", reason=_coerce_str(payload, "reason"))
            parts = payload.get("parts")
            part = parts[0] if isinstance(parts, list) and len(parts) == 1 else None
            if isinstance(part, dict) and part.get("type") == "meme":
                topic = part.get("topic")
                return PlannerDecision(reason=_coerce_str(payload, "reason"),
                                       parts=[ReplyPart("meme", topic if isinstance(topic, str) and topic in ALLOWED_TOPICS else "")])
            if isinstance(part, dict) and part.get("type") == "text":
                return PlannerDecision(reason=_coerce_str(payload, "reason"), parts=[ReplyPart("text")])
            raise ValueError("Planner 返回无效空档分享计划，终止本轮")

        decision = _normalize_decision(payload, default_action, mode)
        if followup_context and not is_direct and decision.action != "silent":
            evidence = payload.get("followup_evidence")
            target = payload.get("followup_target")
            anchor = next((key for key in followup_anchors if str(key) == str(payload.get("followup_anchor_id"))),
                          followup_anchors[0] if len(followup_anchors) == 1 else None)
            if target != "bot" or not isinstance(evidence, str) or not evidence.strip():
                decision = PlannerDecision(action="silent", reason="未确认当前消息在回应 bot 的具体发言", parts=[])
            elif followup_anchors and anchor is None:
                decision = PlannerDecision(action="silent", reason="未能定位本轮接续的 bot 发言", parts=[])
            else:
                decision.followup_anchor = anchor
        unavailable = [part.type for part in decision.parts if part.type in allowed_media and not allowed_media[part.type]]
        if unavailable:
            decision.parts = [ReplyPart("text")]
            decision.media_unavailable = True
        if decision.parts and decision.should_continue:
            selected_ids = payload.get("reply_hint")
            if isinstance(selected_ids, list):
                available = {str(row.message_id): row for row in candidates if row.message_id is not None}
                ids = dict.fromkeys(str(item) for item in selected_ids if type(item) in {int, str})
                decision.reply_hint = tuple(available[key] for key in ids if key in available)[:3]
            decision.addressing = select_addressing(
                payload, candidates, bot_self_id=bot_self_id, allow_reply=config.enable_targeted_reply,
            )
            if decision.addressing.handoff:
                decision.action = "reply"
                decision.parts = [ReplyPart("text")]
        logger.info(
            f"[planner] mode={mode} group={group_id} action={decision.action} "
            f"topic={decision.topic_state} parts={decision.parts_label} "
            f"reply_mode={decision.reply_mode} "
            f"required_tool={decision.required_tool or '-'} "
            f"qq_reply={decision.addressing.reply_to is not None} qq_at={decision.addressing.mention is not None} "
            f"reason={decision.reason[:80]}"
        )
        if window is not None:
            try:
                await memory_manager.advance_proactive_cursor(session_id, unread_through)
            except Exception as exc:
                logger.warning(f"[planner] 主动窗口进度保存失败 session={session_id}: {type(exc).__name__}")
        return decision
    except Exception as e:
        logger.warning(f"[planner] 决策失败，终止本轮: {type(e).__name__}: {e}")
        raise


async def execute_planned_side_effect(decision: Optional[PlannerDecision]) -> str:
    """Execute safe side effects selected by planner before final generation."""
    if not decision:
        return ""

    if decision.action == "poke":
        target_id = decision.poke_target_id or "sender"
        try:
            from .tools import send_poke

            result = await send_poke(target_id, reason=decision.reason)
            logger.info(f"[planner] 预执行戳一戳 target={target_id}: {result[:80]}")
            return result
        except Exception as e:
            logger.warning(f"[planner] 预执行戳一戳失败: {e}")
            return f"send_poke failed: {e}"

    return ""
