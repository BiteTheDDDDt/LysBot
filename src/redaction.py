"""Local credential checks and redaction for diagnostic text. No network or logging."""
from __future__ import annotations

import os
import re
from functools import lru_cache
from urllib.parse import quote, quote_plus

MASK = "[REDACTED]"
# High-confidence literals only for shared files. Code mentioning API_KEY is fine.
SECRET_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{20,}|AIza[A-Za-z0-9_-]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|"
    r"github_pat_[A-Za-z0-9_]{30,})\b|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
)
_FIELD = (
    r"(?:authorization|proxy-authorization|(?:x[-_](?:goog[-_])?)?api[-_]?key|"
    r"(?:access|refresh|auth|id)[-_]?token|token|client[-_]?secret|secret|password|cookie|set-cookie|"
    r"(?:[a-z0-9]+_){1,4}(?:api_key|token|password|secret))"
)
_FIELD_NAME = re.compile(_FIELD, re.I)
_ASSIGNMENT = re.compile(
    rf"""(?i)(\b{_FIELD}["']?\s*[:=]\s*)"""
    r"""("(?:[^"\\\r\n]|\\.)*"|'(?:[^'\\\r\n]|\\.)*'|\[REDACTED\]|[^\s,;&"'\]}]+)"""
)
_AUTH = re.compile(r"(?i)\b(?:bearer|basic)\s+(?:\[REDACTED\]|[a-z0-9._~+/=-]+)")
_URL = re.compile(r"(?i)(https?://)[^\s/?#@]+@")
_QUERY = re.compile(r"(?i)([?&](?:key|sig|signature|x-amz-signature|x-goog-signature)=)[^\s&#\"'<>]+")
_SHORT_KEY = re.compile(r"(?i)\bsk-[a-z0-9_-]{12,}")


def credential_values(values):
    """Use injected secrets, including opaque proxy, OneBot and community credentials."""
    secrets = set()
    for name, raw in values.items():
        if not name.upper().endswith(("_API_KEY", "_APIKEY", "_TOKEN", "_SECRET", "_PASSWORD")):
            continue
        if isinstance(raw, str) and (value := raw.strip()):
            secrets.update((value, quote(value, safe=""), quote_plus(value)))
    return tuple(sorted(secrets, key=len, reverse=True))


@lru_cache(maxsize=1)
def runtime_credentials():
    # First use after bootstrap has loaded dotenv. Configuration is fixed for this process.
    return credential_values(os.environ)


def contains_credential(text, credentials):
    return bool(SECRET_PATTERN.search(text)) or any(key in text for key in credentials)


def redact(text: object) -> str:
    value = str(text)
    for key in runtime_credentials():
        value = value.replace(key, MASK)
    value = _URL.sub(r"\1" + MASK + "@", value)
    value = _AUTH.sub(MASK, value)
    value = _QUERY.sub(r"\1" + MASK, value)

    def hide_field(match):
        quote_char = match[2][0] if match[2][0] in ("'", '"') else ""
        return match[1] + quote_char + MASK + quote_char

    value = _ASSIGNMENT.sub(hide_field, value)
    return _SHORT_KEY.sub(MASK, SECRET_PATTERN.sub(MASK, value))


def redact_fields(obj):
    """Copy only diagnostic data, preserving typed status, timing and retry fields."""
    if isinstance(obj, dict):
        return {redact(key): MASK if _FIELD_NAME.fullmatch(str(key)) else redact_fields(value)
                for key, value in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [redact_fields(value) for value in obj]
    return redact(obj) if isinstance(obj, str) else obj
