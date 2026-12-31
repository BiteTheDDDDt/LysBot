"""Provider 注册表 + spec 解析。

每个 provider 是一组「API 协议 + key/url 来源」。具体使用哪个模型由调用方传入
spec 字符串决定，格式为 `provider:model_id`，例如
`nvidia:moonshotai/kimi-k2.5`、`gemini:gemini-3-flash-preview`。

调用链：
    .env -> config 字段（API key/URL）
    providers.py -> PROVIDERS（字段映射 + 协议 + 能力位）
    roles.py -> 把 role 名解析成 spec 字符串列表
    models.py -> 按 spec 懒建 adapter
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple



@dataclass(frozen=True)
class ProviderSpec:
    name: str
    adapter_kind: str            # "openai" | "claude" | "volc"
    api_key_attr: str            # config 字段名
    base_url_attr: str
    default_extra: Optional[Dict[str, Any]] = None  # 每次请求附带的 extra_body
    supports_web_search: bool = False                # provider-wide native search; GPT is checked per model below
    auth_header: Optional[str] = None                # 非空则用此 header 名注入 api_key（如小米的 "api-key"），否则走标准 Authorization: Bearer


PROVIDERS: Dict[str, ProviderSpec] = {
    "deepseek":   ProviderSpec("deepseek",   "openai", "deepseek_api_key",   "deepseek_base_url"),
    "openai":     ProviderSpec("openai",     "openai", "openai_api_key",     "openai_base_url"),
    "cliproxyapi": ProviderSpec("cliproxyapi", "openai", "cliproxyapi_api_key", "cliproxyapi_base_url"),
    "nvidia":     ProviderSpec("nvidia",     "openai", "nvidia_api_key",     "nvidia_base_url"),
    "dashscope":  ProviderSpec("dashscope",  "openai", "dashscope_api_key",  "dashscope_base_url",
                               supports_web_search=True),
    "google":     ProviderSpec("google",     "openai", "google_api_key",     "google_base_url"),
    "openrouter": ProviderSpec("openrouter", "openai", "openrouter_api_key", "openrouter_base_url",
                               default_extra={"reasoning": {"enabled": True}}),
    "siliconflow": ProviderSpec("siliconflow", "openai", "siliconflow_api_key", "siliconflow_base_url"),
    "tencentmaas": ProviderSpec("tencentmaas", "openai", "tencentmaas_api_key", "tencentmaas_base_url"),
    "anthropic":  ProviderSpec("anthropic",  "claude", "anthropic_api_key",  "anthropic_base_url"),
    "volc":       ProviderSpec("volc",       "volc",   "volc_api_key",       "volc_base_url"),
    "xiaomimimo": ProviderSpec("xiaomimimo", "openai", "xiaomimimo_api_key", "xiaomimimo_base_url",
                               auth_header="api-key"),
}


# 已实测不支持 OpenAI tools 协议的 (provider, model_id 子串) 黑名单。
# 这里只保留具体模型例外；不要用空子串禁用整个 provider。
TOOL_UNSUPPORTED_RULES: List[Tuple[str, str]] = []

# 按完整 ID 匹配，避免把语音、绘图或其他专用接口当作对话接口。
_GPT6 = r"6(?:\.\d+)?-(?:astra|sol|terra|luna)"
_SNAPSHOT = r"(?:-\d{4}-\d{2}-\d{2})?"
_GPT_VISION = re.compile(
    rf"gpt-(?:{_GPT6}|5(?:\.\d+)?(?:-mini|-nano)?|5\.6-(?:sol|terra|luna)"
    rf"|4o(?:-mini)?|4\.1(?:-mini|-nano)?){_SNAPSHOT}"
)
_GPT_SEARCH = re.compile(rf"gpt-(?:{_GPT6}|5\.6-(?:sol|terra|luna)|5\.5){_SNAPSHOT}")

# 保留兼容网关已有的子串匹配规则（包括带渠道前缀的别名）。
VISION_RULES: List[Tuple[str, str]] = [
    ("cliproxyapi", "gpt-5."),
    ("cliproxyapi", "gpt-6-luna"),
    ("cliproxyapi", "gemini"),
    ("cliproxyapi", "claude"),
    ("nvidia", "gemma"),
    ("nvidia", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"),
    ("google", "gemma"),
    ("siliconflow", "qwen"),
    ("siliconflow", "VL"),
    ("siliconflow", "GLM-4.6V"),
    ("siliconflow", "GLM-4.5V"),
]

# Image-generation endpoints are not usable as chat vision models.
VISION_EXCLUDES: List[Tuple[str, str]] = [
    ("cliproxyapi", "image"),
]

# 支持文本转语音输出的 (provider, model_id 子串) 白名单。
# TTS 使用 provider 原生音频协议，不经过普通 OpenAI chat adapter。
TTS_RULES: List[Tuple[str, str]] = [
    ("google", "tts"),
]

# 支持专用图片生成端点的 (provider, model_id 子串) 白名单。
# 图片生成不经过普通 chat/vision adapter。
IMAGE_GENERATION_RULES: List[Tuple[str, str]] = [
    ("cliproxyapi", "gpt-image"),
    ("openai", "gpt-image"),
]


def parse_spec(spec: str) -> Tuple[str, str]:
    """`'nvidia:moonshotai/kimi-k2.5'` -> `('nvidia', 'moonshotai/kimi-k2.5')`"""
    if not isinstance(spec, str):
        raise ValueError(f"spec 必须是字符串: {spec!r}")
    s = spec.strip()
    if ":" not in s:
        raise ValueError(f"无效的 spec {spec!r}（应为 provider:model_id 格式）")
    provider, _, model_id = s.partition(":")
    provider = provider.strip()
    if provider == "codexproxy":
        provider = "cliproxyapi"
    model_id = model_id.strip()
    if not provider or not model_id:
        raise ValueError(f"无效的 spec {spec!r}（provider 或 model_id 为空）")
    if provider not in PROVIDERS:
        raise ValueError(f"未知 provider {provider!r}（已注册: {', '.join(PROVIDERS)}）")
    return provider, model_id


def parse_chain(raw: str | None) -> List[str]:
    """`'a:x | b:y | c:z'` -> `['a:x', 'b:y', 'c:z']`，过滤空项。"""
    if not raw:
        return []
    return [re.sub(r"^codexproxy\s*:", "cliproxyapi:", p.strip()) for p in raw.split("|") if p.strip()]


TEXT_ROLES = ("general", "chat", "planner", "participation", "memory")
SPECIAL_TOOL_ROLES = ("search", "vision", "tts", "image_gen")
LEGACY_ROUTE_KEYS = ("MODEL_FALLBACK", "MODEL_SUMMARY", "MODEL_IMPORTANT_INFO")


def model_chain(values, role: str) -> tuple[str, list[str], list[str]]:
    """Resolve the source key, local slots and shared tail for runtime and offline diagnostics."""
    key = "MODEL_" + role.upper()
    raw = (values.get(key) or "").strip()
    if role in SPECIAL_TOOL_ROLES:
        return key, parse_chain(raw), []
    if role not in TEXT_ROLES:
        raise ValueError(f"未知模型用途 role={role!r}")

    general = parse_chain(values.get("MODEL_GENERAL"))
    # A legacy GENERAL may contain private backups. Do not promote these to
    # every other role until the operator has migrated the old keys.
    legacy = any(k in values for k in LEGACY_ROUTE_KEYS)
    shared = parse_chain(values.get("MODEL_FALLBACK")) if legacy else general[1:]
    if legacy and role == "memory" and not raw:
        summary = (values.get("MODEL_SUMMARY") or "").strip()
        facts = (values.get("MODEL_IMPORTANT_INFO") or "").strip()
        if (parse_chain(summary) if summary else general) != (parse_chain(facts) if facts else general):
            raise ValueError("MODEL_SUMMARY 与 MODEL_IMPORTANT_INFO 的模型链不同，请明确设置 MODEL_MEMORY")
        if summary or facts:
            return ("MODEL_SUMMARY" if summary else "MODEL_IMPORTANT_INFO"), parse_chain(summary or facts), shared
    if role == "general" or not raw:
        return "MODEL_GENERAL", general if legacy else general[:1], shared
    return key, parse_chain(raw), shared


def planner_decision_spec(raw: str, api_key: str) -> str | None:
    """Validate the optional single-model shortcut without importing bot config."""
    if not isinstance(raw, str) or not isinstance(api_key, str):
        return None
    key = api_key.strip()
    placeholders = ("your_", "your-", "replace-with", "replace_with", "placeholder", "changeme")
    if not key or key.lower().startswith((*placeholders, "<", "${")) or any(c.isspace() for c in key):
        return None
    match = re.fullmatch(r"openai[ \t]*:[ \t]*([a-zA-Z0-9][a-zA-Z0-9._-]*)", raw.strip())
    if not match:
        return None
    model_id = match[1]
    # Model IDs are logged. Never accept a misplaced key as the model name.
    if model_id == key or (len(key) >= 8 and key in model_id) or model_id.lower().startswith((*placeholders, "sk-")):
        return None
    return f"openai:{model_id}"


def provider_configured(provider: str) -> bool:
    """该 provider 是否在 .env 里配了 API key。"""
    from .config import config
    provider = "cliproxyapi" if provider == "codexproxy" else provider
    pspec = PROVIDERS.get(provider)
    if not pspec:
        return False
    return bool(getattr(config, pspec.api_key_attr, ""))


def get_provider_proxy(provider: str) -> Optional[str]:
    """读取 provider 级代理配置。

    示例：
      PROVIDER_PROXY_GOOGLE=http://127.0.0.1:7890
      PROVIDER_PROXY_OPENROUTER=http://127.0.0.1:7890

    未配置则直连；值为 none/direct/false/0 也视为直连。
    """
    provider = "cliproxyapi" if provider == "codexproxy" else provider
    key = f"PROVIDER_PROXY_{provider.upper().replace('-', '_')}"
    raw = os.getenv(key, "").strip()
    if not raw and provider == "cliproxyapi":
        raw = os.getenv("PROVIDER_PROXY_CODEXPROXY", "").strip()
    raw = raw or os.getenv("PROVIDER_PROXY_ALL", "").strip()
    if raw.lower() in {"", "none", "null", "direct", "false", "0"}:
        return None
    return raw


def configured_providers() -> List[str]:
    return [p for p in PROVIDERS if provider_configured(p)]


def model_supports_tools(spec: str) -> bool:
    """该 spec 是否支持自动工具调用。"""
    try:
        provider, model_id = parse_spec(spec)
    except ValueError:
        return False
    for p, sub in TOOL_UNSUPPORTED_RULES:
        if provider == p and (not sub or sub in model_id):
            return False
    return True


# Anthropic tool-use docs define these choices at
# https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/implement-tool-use.
# This rule covers the listed Sonnet/Opus 5.5-5.6 and Fable/Mythos 5.1-5.2 IDs only.
# Those families disallow forced choices regardless of thinking mode.
_ANTHROPIC_FORCED_TOOL_UNSUPPORTED = re.compile(
    r"^(?:claude-)?(?:sonnet|opus)-(?:5[.-]5|5[.-]6)(?:[-.]|$)"
    r"|^(?:claude-)?(?:fable|mythos)-(?:5[.-]1|5[.-]2)(?:[-.]|$)",
    re.IGNORECASE,
)


def model_supports_forced_tools(spec: str, extra_body: Optional[Dict[str, Any]] = None) -> bool:
    """Whether a model can honor an explicit Anthropic `any` or named tool choice."""
    try:
        provider, model_id = parse_spec(spec)
    except ValueError:
        return False
    if not model_supports_tools(spec):
        return False
    if provider == "anthropic" and _ANTHROPIC_FORCED_TOOL_UNSUPPORTED.match(model_id):
        return False
    thinking = (extra_body or {}).get("thinking")
    return not (provider == "anthropic" and isinstance(thinking, dict)
                and thinking.get("type") == "enabled")


def supports_vision(spec: str) -> bool:
    try:
        provider, model_id = parse_spec(spec)
    except ValueError:
        return False
    model_id_lower = model_id.lower()
    for p, sub in VISION_EXCLUDES:
        if provider == p and (not sub or sub.lower() in model_id_lower):
            return False
    if provider in {"openai", "cliproxyapi"} and _GPT_VISION.fullmatch(model_id_lower):
        return True
    for p, sub in VISION_RULES:
        if provider == p and (not sub or sub.lower() in model_id_lower):
            return True
    return False


def supports_tts(spec: str) -> bool:
    try:
        provider, model_id = parse_spec(spec)
    except ValueError:
        return False
    model_id_lower = model_id.lower()
    for provider_name, model_substring in TTS_RULES:
        if provider == provider_name and (
            not model_substring or model_substring.lower() in model_id_lower
        ):
            return True
    return False


def supports_image_generation(spec: str) -> bool:
    try:
        provider, model_id = parse_spec(spec)
    except ValueError:
        return False
    model_id_lower = model_id.lower()
    for provider_name, model_substring in IMAGE_GENERATION_RULES:
        if provider == provider_name and (
            not model_substring or model_substring.lower() in model_id_lower
        ):
            return True
    return False


def web_search_backend(spec: str) -> Optional[str]:
    """Only allow models whose native search protocol is implemented here.

    CLIProxyAPI also serves Gemini/Grok/image models: an OpenAI-compatible chat
    endpoint alone does not imply Responses web_search support.
    """
    try:
        provider, model_id = parse_spec(spec)
    except ValueError:
        return None
    if provider == "dashscope":
        return "dashscope"
    if provider in {"openai", "cliproxyapi"} and _GPT_SEARCH.fullmatch(model_id.lower()):
        return "openai_responses"
    return None


def supports_web_search(spec: str) -> bool:
    return web_search_backend(spec) is not None
