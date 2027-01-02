"""Delivery acknowledgements shared by digests and generated media."""
import asyncio
import time
from dataclasses import dataclass

from nonebot import logger
from src.onebot_receipts import has_message_receipt, is_definite_send_failure

from .conversation import ensure_send_allowed
from .delivery_outbox import DeliveryOutbox
from .execution import ExecutionPolicy, execution_scope
from .config import config
from .qq_addressing import QQAddressing

SEND_POLICY = ExecutionPolicy("delivery.send", permission="send",
                              timeout=lambda: max(1.0, float(config.delivery_timeout)), check_result=False)

# OneBot failure codes also cover permission and rate limits. Only these image-specific
# diagnostics from the adapters identify a rejection that changing the medium can resolve.
IMAGE_REJECTION_DETAILS = {
    "unknown message segment type: image",
    'message segment "image" is missing required or usable fields',
    'message element "image" requires a file/url source or a complete fast-upload fingerprint',
}


async def deliver_once(send, *, session_id=None):
    """Return the receipt status or propagate an explicit OneBot rejection."""
    try:
        async with execution_scope(SEND_POLICY, session_id=session_id):
            receipt = await send()
    except Exception as error:
        if is_definite_send_failure(error):
            raise
        logger.warning(f"[投递] 回执未确认，不自动重发: {type(error).__name__}: {error}")
        return "unconfirmed", None
    if not has_message_receipt(receipt):
        return "unconfirmed", None
    return "sent", receipt


@dataclass
class MediaIntro:
    """Only a confirmed QQ receipt carries visible text into the turn history."""
    media_type: str
    status: str = ""
    text: str = ""
    message_id: int | None = None
    model_spec: str | None = None


async def deliver_media(bot, *, group_id, user_id, media_type, data, caption: str = "",
                        addressing: QQAddressing = QQAddressing(), description: str = "",
                        intro: MediaIntro | None = None):
    """Send an already generated artifact, independently from its producer."""
    from nonebot.adapters.onebot.v11 import Message, MessageSegment
    from .agent_runner import current_run, deliver_reply, record_tool_delivery
    from .conversation import session_key
    if media_type not in {"image", "voice"}:
        raise ValueError(f"Unsupported media type: {media_type}")
    segment = MessageSegment.image(data) if media_type == "image" else MessageSegment.record(data)
    message = addressing.prefix(include_reply=media_type != "image") + segment if group_id else Message([segment])
    if caption:
        message.append(MessageSegment.text("\n" + caption))
    async def send(payload):
        if group_id:
            return await bot.send_group_msg(group_id=group_id, message=payload)
        return await bot.send_private_msg(user_id=user_id, message=payload)

    run = current_run.get()
    if run and run.render_media_intro:
        from .model_types import response_stage
        from .network_retry import remaining_retry_budget
        from .response_safety import INVALID_REPLY
        intro = intro or MediaIntro(media_type)
        intro.status = "failed"
        try:
            # The artifact is ready. Give its QQ send the existing delivery budget.
            intro_budget = min(run.remaining(), remaining_retry_budget()) - config.delivery_timeout
            async with asyncio.timeout(max(0, intro_budget)):
                text, response = await run.render_media_intro(description)
                if text and text != INVALID_REPLY.rstrip("。"):
                    intro.status = "unconfirmed"
                    receipt = await deliver_reply(
                        response, text, lambda: send(MessageSegment.text(text)), bot=bot, group_id=group_id,
                    )
                    if has_message_receipt(receipt):
                        intro.message_id = int(receipt["message_id"])
                        intro.status = "sent"
                        intro.text = text
                        intro.model_spec = getattr(response, "model_spec", None)
                        if stage := response_stage(response):
                            run.delivered_intro = (text, stage, time.time())
        except Exception as error:
            if is_definite_send_failure(error.__cause__ or error):
                intro.status = "failed"
            logger.warning(f"[投递] 媒体前文字未完成，继续投递已准备的媒体: {type(error).__name__}")
    try:
        status, receipt = await deliver_once(lambda: send(message), session_id=session_key(user_id, group_id))
    except asyncio.CancelledError:
        await record_tool_delivery("unconfirmed", None)
        raise
    await record_tool_delivery(status, receipt)
    return status, receipt


def _is_image_rejection(info: dict) -> bool:
    details = {str(info[key]).strip().lower() for key in ("message", "wording") if info.get(key)}
    return bool(details) and details <= IMAGE_REJECTION_DETAILS


async def deliver_digest(
    bot, group_id: int, *, outbox: DeliveryOutbox, key: str, payload: dict,
    text: str, image: str | None = None,
) -> str:
    """Share image/text acknowledgement handling and a durable idempotency key."""
    attempts = [("image", image), ("text", text)] if image else [("text", text)]

    async def finish_safely(status, *, result=None, error=None):
        try:
            await outbox.finish(key, status, attempt_token=attempt_token, message_id=(result or {}).get("message_id"),
                                error_type=type(error).__name__ if error else None)
        except Exception as checkpoint_error:
            # The durable sending claim still prevents a second network attempt.
            logger.error(f"[投递] 回执保存失败 key={key}: {checkpoint_error}")

    for medium, message in attempts:
        ensure_send_allowed(group_id)
        attempt_token = await outbox.claim(key, group_id=group_id, medium=medium, payload=payload)
        if attempt_token is None:
            return "already_attempted"
        try:
            ensure_send_allowed(group_id)
        except BaseException:
            # No network call started, so invalidation is a safe retry boundary.
            await outbox.finish(key, "failed", attempt_token=attempt_token, error_type="superseded_before_send")
            raise
        try:
            status, result = await deliver_once(
                lambda: bot.send_group_msg(group_id=group_id, message=message), session_id=f"group_{group_id}")
        except asyncio.CancelledError as error:
            await finish_safely("unknown", error=error)
            raise
        except Exception as error:  # noqa: BLE001 - every in-flight adapter error needs an outbox outcome
            if is_definite_send_failure(error):
                if medium == "image" and _is_image_rejection(error.info):
                    # Persist the negative response before starting a second network attempt.
                    await outbox.finish(key, "failed", attempt_token=attempt_token, error_type=type(error).__name__)
                    logger.warning(f"[投递] 图片消息段未通过校验，回退文本 group={group_id}")
                    continue
                await finish_safely("rejected", error=error)
                logger.warning(f"[投递] OneBot 拒绝发送，停止本条任务 key={key} medium={medium}")
                return "rejected"
            await finish_safely("unknown", error=error)
            logger.warning(f"[投递] 回执未确认，停止自动重发 key={key}: {error}")
            return f"{medium}_unconfirmed"
        if status != "sent":
            await finish_safely("unknown", error=ValueError("No message receipt"))
            return f"{medium}_unconfirmed"
        await finish_safely("sent", result=result)
        return medium
    raise RuntimeError("No digest delivery attempted")
