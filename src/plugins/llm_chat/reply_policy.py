"""Reply style guidance and non-destructive delivery cleanup."""
from dataclasses import dataclass, replace, field
from typing import Optional, TYPE_CHECKING
from .qq_addressing import QQAddressing

from nonebot import logger

if TYPE_CHECKING:
    from .planner import PlannerDecision
    from .followups import Window


REPLY_MODE_GUIDANCE = (
    "按本轮需要选 reply_mode。随口的感叹、笑声、简单确认优先 tiny。"
    "普通聊天、表达看法、接话补充用 sentence，一句自然短话就够。调查、讲解或创作确需展开才用 detailed。用户指定的篇幅优先。"
)


@dataclass(frozen=True)
class SocialReply:
    """The participation planner already has everything needed for one reaction."""
    reason: str
    stage: dict | None


@dataclass(frozen=True)
class ReplyPolicy:
    scene: str = "chat"
    detailed: bool = False
    tiny: bool = False
    text_parts: int | None = None
    addressing: QQAddressing | None = field(default=None, compare=False)
    implicit_followup: bool = False
    text_before_media: bool = False
    followup_anchor: Optional["Window"] = None
    text_only: bool = True
    reply_format: str = "text"
    requested_format: str | None = None
    social_reply: SocialReply | None = None

    @property
    def mode(self) -> str:
        return "tiny" if self.tiny else "detailed" if self.detailed else "sentence"

    @property
    def optional_participation(self) -> bool:
        return self.scene == "proactive" or self.implicit_followup

    @property
    def max_chars(self) -> int:
        return 500 if self.detailed else 80

    @property
    def max_text_parts(self) -> int:
        return 1 if self.tiny or self.reply_format != "text" else 2

    def resolve(self, *, mode="", text_parts=None, reply_format="text", required_tool=None):
        """Resolve a provisional participation style once, after the execution plan."""
        result = self
        if mode and not required_tool and self.scene in {"chat", "multiuser", "close", "proactive", "poke"}:
            result = replace(self, tiny=mode == "tiny",
                             detailed=mode == "detailed" and self.scene in {"chat", "multiuser"})
        if reply_format != "text":
            return replace(result, reply_format=reply_format, text_parts=1, tiny=False)
        if text_parts:
            limit = 1 if required_tool or self.scene in {"close", "jrrp"} else result.max_text_parts
            return replace(result, text_parts=min(text_parts, limit))
        return result

    def system_hint(self) -> str:
        if self.reply_format != "text":
            body_rule = (
                "正文会渲染为图片卡片，用 Markdown 排版，可用 # 标题、列表和表格。标题避免重复引言，整篇不用代码块包裹。"
                "来源链接会在卡片外发送。正文和表格中只标来源名，有链接就在文末空一行后每行写一个完整 URL，可带简短来源名或用 Markdown 链接。"
                if self.reply_format == "markdown_card" else
                "正文会放入合并转发，按便于阅读和复制的方式分段，保留必要原文、代码缩进和完整链接。"
            )
            return (
                f"【本轮回复规则：{self.scene}】\n"
                "首行用群聊口吻写一句能单独成立的简短结论或具体发现，让群友直接看到重点。空一行，再写完整正文。"
                "引言用纯文本，直接写内容，省去“导语”“正文”等标签、JSON 包装和 @ 标记。"
                + body_rule
            )
        if self.tiny:
            return (
                f"【本轮回复规则：{self.scene} / 极短】\n"
                "只随口回一个词，语气词、笑声也行，能短就短，不带标点符号。不必凑词组或沿用上句的句式。"
            )
        if self.detailed:
            length_rule = (
                "按问题需要展开，先给结论，再补关键依据和必要的来源。追问沿用上文，展开新增的部分。"
                "按需分段、列步骤或保留原文。"
            )
        else:
            length_rule = (
                "通常一句自然短话就够，能用一个词接住也行。闲聊只说最想说的一点。"
                "简单问答直接给结果，条件或依据影响理解时再补。"
            )
        if self.text_parts == 2:
            length_rule += "本轮发两条，在两条完整内容之间留一个空行。"
        elif self.text_parts == 1:
            length_rule += "本轮只发一条消息。"
        return f"【本轮回复规则：{self.scene} / {'详细' if self.detailed else '简短'}】\n" + length_rule


SHORT_REPLY = ReplyPolicy()
DETAILED_REPLY = ReplyPolicy(detailed=True)
PROACTIVE_REPLY = ReplyPolicy(scene="proactive")
POKE_REPLY = ReplyPolicy(scene="poke")
MEDIA_REPLY = ReplyPolicy(scene="media_followup")


def current_request_text(event, fallback: str = "") -> str:
    """Prefer the sender's own text over expanded references and image descriptions."""
    getter = getattr(event, "get_plaintext", None)
    return getter() if callable(getter) else fallback


def select_reply_policy(
    *, scene: str = "chat", decision: Optional["PlannerDecision"] = None,
    implicit_followup: bool = False,
) -> ReplyPolicy:
    tiny = bool(decision and decision.reply_mode == "tiny")
    if scene in {"proactive", "poke", "media_followup"}:
        policy = ReplyPolicy(scene=scene, tiny=tiny)
    elif decision and decision.required_tool:
        policy = MEDIA_REPLY
    elif decision and decision.action in {"close", "poke"}:
        policy = ReplyPolicy(scene=decision.action, tiny=tiny)
    else:
        base = DETAILED_REPLY if decision and decision.reply_mode == "detailed" else SHORT_REPLY
        policy = replace(base, scene=scene, tiny=tiny)
    if not decision:
        return replace(policy, implicit_followup=implicit_followup)
    return replace(
        policy,
        addressing=decision.addressing,
        social_reply=decision.social_reply,
        requested_format=decision.requested_format,
        # Several eligible threads may exist before a specific one is identified.
        implicit_followup=implicit_followup or decision.followup_anchor is not None,
        followup_anchor=decision.followup_anchor,
        text_before_media=bool(decision.required_tool and decision.parts[0].type == "text"),
        text_only=bool(decision.parts) and decision.text_part_count == len(decision.parts) and not decision.media_unavailable,
    )


def constrain_plan(
    decision: Optional["PlannerDecision"], policy: ReplyPolicy,
) -> Optional["PlannerDecision"]:
    if not decision:
        return None
    if not decision.should_continue or decision.meme_part or decision.required_tool:
        return decision
    # Media keep their original order. Only a standalone text may gain a second bubble.
    count = min(policy.text_parts or decision.text_part_count, policy.max_text_parts)
    if count == decision.text_part_count:
        return decision
    from .planner import ReplyPart
    return replace(decision, parts=[ReplyPart("text") for _ in range(count)])


def finalize_reply_text(text: str) -> str:
    """Prevent tool payloads from being sent and remove trailing periods without clipping prose."""
    from .response_safety import INVALID_REPLY, is_tool_call_text

    result = (text or "").strip()
    if is_tool_call_text(result):
        logger.warning("[reply_policy] 拦截待发送的工具调用 JSON")
        result = INVALID_REPLY
    return result.rstrip("。")
