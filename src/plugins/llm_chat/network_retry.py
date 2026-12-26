"""One bounded retry policy for outbound API requests, never whole tool turns."""
import asyncio
import math
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from .config import config
from .diagnostics import api_failure, provider_error_code
from .logging_setup import general_logger

_deadline = ContextVar('network_retry_deadline', default=None)
_fallback_available = ContextVar('network_fallback_available', default=False)


@contextmanager
def prefer_fallback(available: bool):
    """Try another configured model before spending a limited budget on retry sleeps."""
    token = _fallback_available.set(available)
    try:
        yield
    finally:
        _fallback_available.reset(token)


class ResponseError(RuntimeError):
    def __init__(self, message, *, status_code, headers=None):
        super().__init__(message)
        self.status_code = status_code
        # The only response metadata consumed by retry_delay. Do not retain cookies
        # or other provider headers on an exception passed to a fallback.
        self.headers = {k.lower(): v for k, v in (headers or {}).items()
                        if k.lower() in ("retry-after", "x-should-retry")}

    @classmethod
    def from_http(cls, response, prefix=""):
        """Keep machine-readable cooldowns, never the raw request/body in the exception."""
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        code = provider_error_code(payload) or "request_failed"
        error = cls(f"{prefix}HTTP {response.status_code}: {code}",
                    status_code=response.status_code, headers=response.headers)
        error.body = {"code": code}
        if code == "model_cooldown":
            seconds = (payload.get("error") or payload).get("reset_seconds")
            if type(seconds) in (int, float):
                error.body["reset_seconds"] = seconds
        return error


class RetryableResponseError(RuntimeError):
    """A provider adapter confirmed the response produced no usable result."""


class StepTimeout(TimeoutError):
    """A local per-step budget expired; the request may already be in flight.

    Raised instead of a bare TimeoutError so the retry policy cannot mistake a
    locally enforced deadline for a transient upstream failure (the cause chain
    still contains TimeoutError, hence the explicit check in retry_delay).
    """


def retry_budget(single_request_timeout):
    retries = max(0, min(2, int(config.network_max_retries)))
    return float(single_request_timeout) * (retries + 1) + max(0, config.network_retry_delay) * retries


def remaining_retry_budget():
    deadline = _deadline.get()
    return deadline - time.monotonic() if deadline is not None else float('inf')


@contextmanager
def retry_scope(seconds):
    old = _deadline.get()
    limit = time.monotonic() + max(0, seconds)
    token = _deadline.set(min(old, limit) if old is not None else limit)
    try:
        yield
    finally:
        _deadline.reset(token)


def retry_delay(error, *, replay_safe=True):
    if isinstance(error, StepTimeout):
        return None
    failure = api_failure(error, operation='request')
    if failure['code'] in {'quota_exhausted', 'authentication_failed', 'access_denied', 'invalid_request'}:
        return None
    chain, seen, current = [], set(), error
    while current is not None and id(current) not in seen:
        seen.add(id(current)); chain.append(current); current = current.__cause__
    statuses = [getattr(e, 'status_code', None) or getattr(getattr(e, 'response', None), 'status_code', None) for e in chain]
    status = next((value for value in statuses if isinstance(value, int)), None)
    names = {type(e).__name__ for e in chain}
    if status is not None and 400 <= status < 500 and status not in (408, 429):
        return None
    connect = bool(names & {'ConnectError', 'ConnectTimeout', 'ConnectionRefusedError'})
    incomplete = isinstance(error, RetryableResponseError)
    transient = status in {429, 500, 502, 503, 504} or connect or incomplete
    if replay_safe:
        transient |= status == 408 or bool(names & {'APIConnectionError', 'APITimeoutError', 'ReadTimeout', 'ReadError', 'RemoteProtocolError', 'ConnectionResetError', 'TimeoutError'})
    elif not incomplete and not connect and status != 429:
        return None  # A submitted image/send request may already have taken effect.
    if not transient:
        return None
    delay = float(config.network_retry_delay)
    for e in chain:
        response = getattr(e, 'response', None)
        headers = getattr(e, 'headers', None) or getattr(response, 'headers', {})
        if headers.get('x-should-retry') == 'false':
            return None
        value = headers.get('retry-after') or headers.get('Retry-After')
        if value is not None:
            try:
                delay = float(value)
            except (ValueError, TypeError):
                try:
                    delay = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
                except (ValueError, TypeError, OverflowError):
                    continue
            break
        body = getattr(e, 'body', None)
        detail = body.get('error', body) if isinstance(body, dict) else {}
        if isinstance(detail, dict) and detail.get('code') == 'model_cooldown':
            if type(seconds := detail.get('reset_seconds')) in (int, float):
                if seconds > 60:
                    return None
                delay = float(seconds)
                break
    if not math.isfinite(delay) or delay > 60:
        return None
    return max(0, delay)


async def request_with_retry(request, *, operation, replay_safe=True, remaining=None, on_retry=None):
    from .conversation import ensure_current_session
    retries = 0 if _fallback_available.get() else max(0, min(2, int(config.network_max_retries)))
    for attempt in range(retries + 1):
        ensure_current_session()
        try:
            result = await request()
            if attempt:
                general_logger.info(f'[network_retry] operation={operation} outcome=recovered attempts={attempt + 1}')
            return result
        except asyncio.CancelledError:
            raise
        except Exception as error:
            delay = retry_delay(error, replay_safe=replay_safe)
            deadline = _deadline.get()
            left = deadline - time.monotonic() if deadline is not None else float('inf')
            if remaining is not None:
                left = min(left, remaining())
            if attempt >= retries or delay is None or left <= delay + 5:
                raise
            general_logger.warning(f'[network_retry] operation={operation} attempt={attempt + 2} delay={delay:g}s error={type(error).__name__}')
            if on_retry is not None:
                on_retry(error)
            await asyncio.sleep(delay)


async def post_with_retry(client, url, *, headers, body, operation, files=None, replay_safe=False, call=None, decode=None):
    async def request():
        if call is not None:
            call.start()
        response = await client.post(url, headers=headers, **({'data': body, 'files': files} if files else {'json': body}))
        if response.status_code >= 400:
            raise ResponseError.from_http(response)
        return decode(response) if decode is not None else response
    return await request_with_retry(request, operation=operation, replay_safe=replay_safe,
                                    on_retry=call.retry if call is not None else None)
