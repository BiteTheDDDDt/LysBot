"""Settings for QQ official OneBot gateways."""
import os


_TRUE_VALUES = {"1", "true", "yes", "on"}


def qq_official_channel_enabled() -> bool:
    raw = os.getenv("QQ_OFFICIAL_CHANNEL")
    if raw is not None:
        return raw.strip().lower() in _TRUE_VALUES
    try:
        from src.plugins.llm_chat.config import config
        return bool(config.qq_official_channel)
    except Exception:
        return False


def qq_official_virtual_ids_allowed() -> bool:
    raw = os.getenv("QQ_OFFICIAL_ALLOW_VIRTUAL_IDS")
    if raw is not None:
        return raw.strip().lower() in _TRUE_VALUES
    try:
        from src.plugins.llm_chat.config import config
        return bool(config.qq_official_allow_virtual_ids)
    except Exception:
        return False
