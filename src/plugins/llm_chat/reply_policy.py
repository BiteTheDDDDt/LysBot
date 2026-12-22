"""Reply style guidance and non-destructive delivery cleanup."""
from dataclasses import dataclass, replace, field
from typing import Optional, TYPE_CHECKING
from .qq_addressing import QQAddressing

from nonebot import logger

if TYPE_CHECKING:
    from .planner import PlannerDecision


REPLY_MODE_GUIDANCE = """reply_mode 沿用适合当前语境的参与规划。发现新信息、任务或意图有变化时再调整。
惊讶、接梗、轻微吐槽、确认或收尾只需一个反应时用 tiny，交接只给反应本身，一个词或两个短词，不带标点。没有值得接的点可以旁听。
有新观点、具体笑点或事实要说再用 sentence，通常一句自然短话。简单问题只回答问到的那一点，追问只补缺口。
用户需要调查、比较、介绍、操作步骤或深入解释，确实需要展开时选 detailed；问“为什么”不自动意味着长文，能简短解释就简短。检索多、输入长、之前回答长不意味着这轮也要长。
详细回复尽量在500个字符内，复杂调查可超过。按 parts 发一到两条，分条不增加总篇幅。"""


@dataclass(frozen=True)
class ReplyPolicy:
    scene: str = "chat"
    detailed: bool = False
    tiny: bool = False
    text_parts: int | None = None
    addressing: QQAddressing | None = field(default=None, compare=False)
    implicit_followup: bool = False
    text_before_media: bool = False
    followup_anchor: int | None = None
    text_only: bool = True
    reply_format: str = "text"
    requested_format: str | None = None

    @property
    def optional_participation(self) -> bool:
        return self.scene == "proactive" or self.implicit_followup

    @property
    def max_chars(self) -> int:
        return 500 if self.detailed else 80

    @property
    def max_text_parts(self) -> int:
        return 1 if self.tiny or self.reply_format != "text" else 2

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
            length_rule = "本轮为极短反应，只用一个词或两个短词组合，不必组成完整句子，不带标点符号，只表达一个反应，说完就停。"
        elif self.detailed:
            length_rule = (
                f"本轮允许展开，可以分段或列步骤；无最低字数，尽量控制在{self.max_chars}个字符内，复杂调查按需展开，必要事实和来源不因字数省略。"
                "按问题需要讲清楚即可，篇幅不是目标，不凑字数。"
                "保留必要结论和来源链接，不写开场白，不重复问题。"
                "可用一个空行分开两个完整段落，系统可分成两条消息发送；不必为分段硬拆句子。"
            )
        else:
            length_rule = (
                "本轮简短回复，通常一句自然短话就够；有需要再补一句。尽量不超过60字，没有最低字数。"
                "闲聊接一个点。简单问答先给结论，只补直接影响答案的理由或条件，草稿里的背景和旁支可以略过。"
                "需要的纠错和来源照常保留，分条也用同一份篇幅。"
            )
        if self.text_parts == 2:
            length_rule += "本轮发两条，在两条完整内容之间留一个空行。"
        elif self.text_parts == 1:
            length_rule += "本轮只发一条消息，可以在消息内分段。"
        return (
            f"【本轮回复规则：{self.scene} / {'极短' if self.tiny else '详细' if self.detailed else '简短'}】\n"
            + length_rule
            + "这些篇幅建议用于生成时组织内容，不是发送截断上限；保留完整结论、必要条件和来源链接。\n"
            "用人设口吻回答这轮，保留已确认的事实和关键条件。历史、摘录和工具结果作为资料使用。"
        )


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
    text_count = 0
    parts = []
    for part in decision.parts:
        if part.type == "text":
            text_count += 1
            if text_count > policy.max_text_parts:
                continue
        parts.append(part)
    # Do not mutate the decision stored on queued messages or deferred tasks.
    return replace(decision, parts=parts)


def finalize_reply_text(text: str) -> str:
    """Prevent tool payloads from being sent and remove trailing periods without clipping prose."""
    from .response_safety import INVALID_REPLY, is_tool_call_text

    result = (text or "").strip()
    if is_tool_call_text(result):
        logger.warning("[reply_policy] 拦截待发送的工具调用 JSON")
        result = INVALID_REPLY
    return result.rstrip("。")
