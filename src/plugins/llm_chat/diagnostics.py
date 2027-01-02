"""Small, credential-free API failure records for model context."""
import re
import time

from src.redaction import redact

# A provider can echo the request, even in fields named "code" and "param".
# Only expose recognized protocol constants, never arbitrary upstream strings.
_PROVIDER_CODES = {
    "invalid_api_key", "auth_unavailable", "upstream_authentication_required",
    "insufficient_quota", "usage_limit_reached", "arrearage", "billing_hard_limit_reached",
    "rate_limit_exceeded", "model_cooldown", "model_not_found", "permission_denied",
    "invalid_request_error", "unsupported_parameter", "unsupported_value", "invalid_value",
    "context_length_exceeded", "max_output_tokens", "content_filter", "server_error",
}
_REQUEST_PARAMS = {
    "max_tokens", "max_completion_tokens", "max_output_tokens", "model", "input", "messages",
    "temperature", "top_p", "reasoning_effort", "reasoning.effort", "tool_choice", "tools",
}


class MissingSearchSources(RuntimeError):
    """The search completed but supplied no usable source metadata."""


def provider_error_code(payload) -> str:
    if isinstance(payload, dict):
        detail = payload.get("error") or payload.get("incomplete_details") or payload
        if isinstance(detail, dict):
            code = detail.get("code") or detail.get("reason") or detail.get("type")
            if isinstance(code, str) and code in _PROVIDER_CODES:
                return code
    return ""


def _chain(error):
    seen, current = set(), error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__


def _code(item):
    return provider_error_code(getattr(item, "body", None)) or provider_error_code({"code": getattr(item, "code", None)})


def api_failure(error, *, operation):
    # Never copy arbitrary response bodies, headers, request URLs or tracebacks.
    operation = redact(operation)
    chain = list(_chain(error))
    text = " ".join(f"{type(item).__name__} {_code(item)} {item}" for item in chain).lower()
    status = next((value for item in chain
                   if isinstance(value := (getattr(item, "status_code", None)
                       or getattr(getattr(item, "response", None), "status_code", None)), int) and 100 <= value < 600), None)
    if not isinstance(status, int):
        match = re.search(r"(?:error code:|http)\s*([1-5]\d{2})\b", text)
        status = int(match[1]) if match else None
    code, reason, retryable = "request_failed", "请求失败，未取得有效结果", False
    if any(isinstance(item, MissingSearchSources) for item in chain):
        return {"operation": operation, "code": "no_verifiable_sources",
                "message": "搜索已返回，但缺少可核实来源。可调整查询或换个来源。",
                "http_status": status, "retryable": False, "observed_at": time.time()}
    if any(getattr(item, "code", None) == "tts_content_filtered" for item in chain):
        return {"operation": operation, "code": "tts_content_filtered", "message": "语音服务拦截了这段音频生成",
                "http_status": status, "retryable": False, "observed_at": time.time()}
    if any(getattr(item, "code", None) == "invalid_audio" for item in chain):
        return {"operation": operation, "code": "invalid_audio", "message": "语音合成结果过短或不完整",
                "http_status": status, "retryable": False, "observed_at": time.time()}
    if status in (400, 404) and any(_code(item) == "model_not_found" for item in chain):
        return {"operation": operation, "code": "model_not_found", "message": "上游当前找不到指定模型",
                "http_status": status, "retryable": False, "observed_at": time.time()}
    for markers, values in (
        (("gemini 没有返回音频",), ("empty_audio", "语音服务没有返回音频", False)),
        (("localprotocolerror", "invalidurl", "unsupportedprotocol"),
         ("invalid_request", "服务地址或请求头无效，需要检查配置", False)),
        (("usage_limit_reached", "insufficient_quota", "arrearage", "balance is insufficient", "billing_hard_limit_reached"),
         ("quota_exhausted", "服务端额度或余额不足，立即重复请求通常无效", False)),
        (("auth_unavailable",),
         ("authentication_failed", "上游网关没有可用的认证", False)),
        (("invalid_api_key", "unauthorized", "authentication"),
         ("authentication_failed", "服务端拒绝身份认证", False)),
        (("unsupported_parameter", "unsupported_value", "invalid_value", "context_length_exceeded"),
         ("invalid_request", "服务端拒绝请求参数，需要修正请求", False)),
        (("timeout", "timed out"), ("timeout", "请求超时，不能据此判断没有资料", True)),
        (("rate limit", "rate_limit", "model_cooldown"),
         ("rate_limited", "服务端限流或模型冷却", True)),
        (("connection", "connecterror"), ("connection_failed", "连接上游服务失败", True)),
    ):
        if any(marker in text or marker in type(error).__name__.lower() for marker in markers):
            code, reason, retryable = values
            break
    else:
        if status == 408:
            code, reason, retryable = "timeout", "上游等待请求超时", True
        elif status == 429:
            code, reason, retryable = "rate_limited", "服务端限流", True
        elif status in {401, 403}:
            code, reason = "access_denied", "服务端拒绝访问"
        elif status and status >= 500:
            code, reason, retryable = "upstream_unavailable", "上游服务异常", True
        elif status == 400:
            code, reason = "invalid_request", "服务端拒绝请求参数，需要修正请求"
    result = {"operation": operation, "code": code, "message": reason,
              "http_status": status, "retryable": retryable, "observed_at": time.time()}
    for item in chain:
        body = getattr(item, "body", None)
        detail = body.get("error", body) if isinstance(body, dict) else None
        seconds = detail.get("reset_seconds") if isinstance(detail, dict) else None
        if type(seconds) in (int, float) and seconds >= 0:
            result["retry_after_seconds"] = int(min(seconds, 604800))
            break
    else:
        delay = re.search(r"(?:reset_seconds|retry_after)[\"']?\s*[:=]\s*(\d{1,12})\b", text)
        if delay:
            result["retry_after_seconds"] = min(int(delay[1]), 604800)
    return result


def failure_summary(error):
    """Short, public-facing failure detail without arbitrary exception text."""
    failure = api_failure(error, operation="diagnostic")
    status = failure["http_status"]
    prefix = f"HTTP {status} " if status else ""
    return f"{prefix}{failure['code']} {failure['message']}"


def error_summary(error):
    """Keep HTTP/SDK failures useful without logging their raw bodies or URLs."""
    if error is None:
        return "无错误详情"
    failure = api_failure(error, operation="log")
    status = failure["http_status"]
    chain = list(_chain(error))
    network_modules = {"httpx", "httpcore", "httpx2", "httpcore2", "openai"}
    if status or any(type(item).__module__.split(".")[0] in network_modules for item in chain):
        code = next((value for item in chain if (value := _code(item))), failure["code"])
        param = next((value for item in chain if isinstance(value := getattr(item, "param", None), str)
                      and value in _REQUEST_PARAMS), None)
        prefix = f"HTTP {status} " if status else ""
        suffix = f" param={param}" if param else ""
        return f"{type(error).__name__}: {prefix}{code}{suffix}"
    detail = redact(str(error).strip())
    if (not detail or detail.endswith(":")) and error.__cause__ is not None:
        detail = (detail + " " + error_summary(error.__cause__)).strip()
    if not detail:
        detail = {"TimeoutError": "请求达到时间限制", "CancelledError": "调用被上层取消（会话取消、停机或总预算耗尽）"}.get(type(error).__name__, "无错误详情")
    return f"{type(error).__name__}: {detail}"
