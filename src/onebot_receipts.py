"""OneBot send outcomes shared by the adapter and the chat plugin."""


def has_message_receipt(receipt):
    return isinstance(receipt, dict) and receipt.get("message_id") is not None


def is_definite_send_failure(error: Exception) -> bool:
    """A lost acknowledgement can carry a failure code even after QQ accepted the message."""
    info = getattr(error, "info", None)
    if isinstance(error, TimeoutError) or not isinstance(info, dict):
        return False
    detail = " ".join(str(info.get(key) or "") for key in ("message", "wording")).lower()
    if any(marker in detail for marker in (
        "timeout", "timed out", "超时", "connection", "disconnect", "连接",
        "no message receipt", "delivery was not confirmed",
    )):
        return False
    retcode = info.get("retcode")
    return type(retcode) is int and retcode != 0 and info.get("status", "failed") == "failed"
