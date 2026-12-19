"""Validate outbound destinations before fetching untrusted URLs.

Message attachments carry attacker-controlled URLs, so a fetch must never reach
loopback, private, link-local or otherwise non-global addresses. The connection
is pinned to the address that was checked, which also removes the second DNS
lookup a redirect or a rebinding answer could exploit.
"""
from __future__ import annotations

import asyncio
import ipaddress
import socket
from contextlib import AsyncExitStack
from time import monotonic
from typing import Callable
from urllib.parse import urlparse

import httpx

FAKE_IP_RANGE = ipaddress.ip_network("198.18.0.0/15")
DOH_ENDPOINT = "https://dns.google/resolve"
ALLOWED_PORTS = {None, 80, 443}
_doh_answers: dict[str, tuple[float, tuple[str, ...]]] = {}


def _check_url(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("invalid_url")
    host = parsed.hostname.rstrip(".")
    if host == "localhost" or "." not in host or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError("local_hostname")
    if parsed.port not in ALLOWED_PORTS:
        raise ValueError("blocked_port")
    return parsed.scheme, host, parsed.port or 443


async def _resolve_host(host, port, client, on_stage):
    resolved = await asyncio.to_thread(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
    addresses = list(dict.fromkeys(ipaddress.ip_address(item[4][0]) for item in resolved))
    if addresses and all(address.is_global for address in addresses):
        return [str(address) for address in sorted(addresses, key=lambda address: address.version)]
    if not addresses or not all(address in FAKE_IP_RANGE for address in addresses):
        raise ValueError("non_public_address")
    # Only the known Fake-IP range takes this path. Never allow that range as a
    # destination: resolve the hostname independently and connect to the real IP.
    shared = client is None
    if shared and (cached := _doh_answers.get(host)) and cached[0] > monotonic():
        if on_stage:
            on_stage("doh_cache")
        return list(cached[1])
    if on_stage:
        on_stage("doh")
    async with AsyncExitStack() as stack:
        if client is None:
            # Shared image lookups must survive the initiating downloader closing its client.
            client = await stack.enter_async_context(httpx.AsyncClient(
                timeout=httpx.Timeout(15.0, connect=5.0), trust_env=False,
            ))
        response = await client.get(DOH_ENDPOINT, params={"name": host, "type": "A"}, follow_redirects=False)
    response.raise_for_status()
    data = response.json()
    answers = data.get("Answer", [])
    addresses = [ipaddress.ip_address(item["data"]) for item in answers if item.get("type") == 1]
    if data.get("Status") != 0 or not addresses or not all(address.is_global for address in addresses):
        raise ValueError("no_public_dns_answer")
    result = list(dict.fromkeys(map(str, addresses)))
    # Include aliases when deciding expiry. Never cache errors or missing TTLs.
    ttls = [item.get("TTL") for item in answers]
    if shared and all(type(ttl) is int and ttl > 0 for ttl in ttls):
        if len(_doh_answers) >= 128 and host not in _doh_answers:
            _doh_answers.pop(next(iter(_doh_answers)))
        _doh_answers[host] = monotonic() + min(60, min(ttls)), tuple(result)
    return result


class _Lookup:
    """One in-flight lookup. Each download times its own wait, including late joins."""

    def __init__(self, host, port):
        self.stage = "dns"
        self.listeners = []
        self.task = asyncio.create_task(_resolve_host(host, port, None, self.set_stage))
        self.task.add_done_callback(lambda task: None if task.cancelled() else task.exception())

    def set_stage(self, stage):
        self.stage = stage
        for listener in self.listeners:
            if listener:
                listener(stage)


_lookups: dict[tuple, _Lookup] = {}


async def _public_addresses(url: str, client=None, *, on_stage=None) -> list[str]:
    """Validate every URL and always recheck system DNS before reusing a public DoH answer."""
    _, host, port = _check_url(url)
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if not literal.is_global:
            raise ValueError("non_public_address")
        return [str(literal)]
    if client is not None:
        return await _resolve_host(host, port, client, on_stage)
    key = (asyncio.get_running_loop(), host, port)
    lookup = _lookups.get(key)
    if lookup is None or lookup.task.done():
        lookup = _lookups[key] = _Lookup(host, port)
    lookup.listeners.append(on_stage)
    try:
        if on_stage:
            on_stage(lookup.stage)
        return await asyncio.shield(lookup.task)
    finally:
        lookup.listeners.remove(on_stage)
        if not lookup.listeners and _lookups.get(key) is lookup:
            _lookups.pop(key)
            if not lookup.task.done():
                lookup.task.cancel()


async def resolve_public_address(url: str, client: httpx.AsyncClient) -> str:
    return (await _public_addresses(url, client))[0]


async def fetch_pinned_bytes(
    url: str,
    *,
    client: httpx.AsyncClient,
    max_bytes: int,
    content_type_prefixes: tuple[str, ...] = (),
    max_redirects: int = 4,
    headers: dict[str, str] | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> tuple[bytes, str]:
    """Stream a public URL with a hard size cap, validating every redirect hop."""
    from urllib.parse import urljoin

    current = url
    for _ in range(max_redirects):
        if on_stage:
            on_stage("resolve")
        addresses = (await _public_addresses(current, on_stage=on_stage))[:3]
        original = httpx.URL(current)
        request_headers = {"Host": original.netloc.decode("ascii"), "Connection": "close", **(headers or {})}
        if on_stage:
            on_stage("request")
        async with AsyncExitStack() as stack:
            for index, address in enumerate(addresses):
                try:
                    response = await stack.enter_async_context(client.stream(
                        "GET", original.copy_with(host=address), headers=request_headers,
                        extensions={"sni_hostname": original.host}, follow_redirects=False,
                    ))
                    break
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    if index + 1 == len(addresses):
                        raise
            if response.is_redirect:
                current = urljoin(current, response.headers.get("location", ""))
                continue
            if on_stage:
                on_stage("headers")
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if content_type_prefixes and content_type and not content_type.startswith(content_type_prefixes):
                raise ValueError(f"unexpected content type: {content_type}")
            declared = int(response.headers.get("content-length") or 0)
            if declared > max_bytes:
                raise ValueError("response exceeds size limit")
            data = bytearray()
            if on_stage:
                on_stage("body")
            async for chunk in response.aiter_bytes():
                data.extend(chunk)
                if len(data) > max_bytes:
                    raise ValueError("response exceeds size limit")
            return bytes(data), content_type
    if on_stage:
        on_stage("redirect")
    raise ValueError("too_many_redirects")
