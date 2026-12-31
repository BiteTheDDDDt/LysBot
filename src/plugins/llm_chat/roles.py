"""文本角色继承通用首选或指定自己的候选，统一追加通用备用。专用能力各自独立。"""
from __future__ import annotations

import os

from .config import config
from .providers import (
    SPECIAL_TOOL_ROLES,
    TEXT_ROLES,
    model_chain,
    parse_spec,
    provider_configured,
    supports_image_generation,
    supports_tts,
    supports_vision,
    supports_web_search,
)


ROLE_MODEL_KEYS = {role: "MODEL_" + role.upper() for role in (*TEXT_ROLES, *SPECIAL_TOOL_ROLES)}


def env_key_for(role: str) -> str:
    try:
        return ROLE_MODEL_KEYS[role]
    except KeyError:
        raise ValueError(f"未知模型用途 role={role!r}") from None


def role_config_source(role: str) -> str:
    """返回实际读取的配置键，供状态展示与排错使用。"""
    return model_chain(os.environ, role)[0]


def shared_fallback() -> list[str]:
    """返回文本角色共用的备用候选，保留重复项和未配置凭据的项。"""
    return model_chain(os.environ, "general")[2]


def resolve_role(role: str) -> tuple[str, list[str]]:
    """按配置顺序返回主模型和备用链，重复项代表再次尝试。"""
    key, chain, shared = model_chain(os.environ, role)
    if not chain:
        raise ValueError(f"role={role}: {key} 的模型链不能为空")
    return chain[0], chain[1:] + shared


def model_allowed_for_role(role: str, spec: str) -> bool:
    """启动校验和运行时共用的工具能力边界。"""
    if role == "vision":
        return supports_vision(spec)
    if role == "search":
        return supports_web_search(spec)
    if role == "tts":
        return supports_tts(spec)
    if role == "image_gen":
        return supports_image_generation(spec)
    return True


def role_available(role: str) -> bool:
    """Configuration is the sole source of optional model availability."""
    return bool(os.environ.get(role_config_source(role), "").strip())


def validate_all() -> list[str]:
    """校验配置来源、候选协议能力和至少一个可用 provider，不发出模型请求。"""
    legacy = sorted(key for key, value in os.environ.items() if key.startswith("ROLE_") and value.strip())
    if legacy:
        return [
            f"旧配置 {', '.join(legacy)} 已停用，请迁移到 MODEL_* 并移除旧键；"
            "参见 docs/configuration.md"
        ]
    if os.environ.get("MODEL_IMAGE_DRIVER", "").strip():
        return ["MODEL_IMAGE_DRIVER 已停用，请移除旧配置项并用 MODEL_IMAGE_GEN 配置生图模型"]

    errors: list[str] = []
    if config.enable_daily_news_broadcast:
        if not config.enable_daily_briefing:
            errors.append("ENABLE_DAILY_NEWS_BROADCAST requires ENABLE_DAILY_BRIEFING=true")
        if not role_available("search"):
            errors.append("ENABLE_DAILY_NEWS_BROADCAST requires MODEL_SEARCH")
    for role, key in ROLE_MODEL_KEYS.items():
        if role in SPECIAL_TOOL_ROLES and not role_available(role):
            continue
        try:
            primary, chain = resolve_role(role)
        except ValueError as exc:
            errors.append(str(exc))
            continue

        usable = False
        for spec in [primary, *chain]:
            try:
                provider, _ = parse_spec(spec)
            except ValueError as exc:
                errors.append(f"{key}: {exc}")
                continue
            if not model_allowed_for_role(role, spec):
                errors.append(f"{key}: {spec!r} 不支持当前 {role} 适配器所需的能力")
                continue
            if provider_configured(provider):
                usable = True
        if not usable:
            errors.append(f"{key}: 没有能力匹配且已配置 API key 的模型候选")

    return errors
