"""Send an original Lys answer as a native QQ group forward."""
from nonebot.adapters.onebot.v11 import Bot, Message, MessageSegment

from .config import PERSONA
from .delivery import SEND_POLICY
from .execution import execution_scope


def _preview(text: str) -> str:
    first = text.lstrip().partition("\n")[0].strip()
    if not first:
        raise ValueError("empty_forward_reply")
    if first.startswith(("```", "~~~")):
        language = first[3:].strip().split()
        first = f"{language[0]} 代码" if language else "代码"
    else:
        first = first.lstrip("# ").strip() or first
    return first if len(first) <= 40 else first[:39] + "…"


async def send_group_forward(bot: Bot, group_id: int, text: str) -> dict:
    """Keep the whole answer copyable. A string content could be parsed as CQ codes."""
    name = PERSONA.name
    preview = _preview(text)
    body = Message(MessageSegment.text(text))
    node = MessageSegment.node_custom(int(bot.self_id), name, body)
    async with execution_scope(SEND_POLICY, session_id=f"group_{group_id}"):
        return await bot.send_group_forward_msg(
            group_id=group_id,
            messages=[node],
            source=f"{name} 的回复",
            news=[{"text": preview}],
            summary=f"查看全文 · {len(text):,} 字符",
            prompt=f"[聊天记录] {name} 的回复",
        )
