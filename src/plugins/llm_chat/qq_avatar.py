"""Retrieve a QQ profile picture for a verified account or the current group."""
import asyncio
import ipaddress
from io import BytesIO
from urllib.parse import urlparse

import httpx
from PIL import Image


async def fetch_qq_avatar(client: httpx.AsyncClient, qq_id: int, *, size: int, group: bool = False) -> bytes | None:
    url = f"https://p.qlogo.cn/gh/{qq_id}/{qq_id}/{size}" if group else "https://q1.qlogo.cn/g"
    params = None if group else {"b": "qq", "nk": qq_id, "s": size}
    return await _fetch_image(client, url, size=size, params=params)


async def fetch_qq_avatar_url(client: httpx.AsyncClient, url: str, *, size: int) -> bytes | None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        return None
    hostname = parsed.hostname.lower()
    if hostname != "qlogo.cn" and not hostname.endswith(".qlogo.cn"):
        return None
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        return None
    try:
        address = ipaddress.ip_address(parsed.hostname)
    except ValueError:
        address = None
    if address and (address.is_private or address.is_loopback or address.is_link_local or address.is_reserved):
        return None
    return await _fetch_image(client, url, size=size)


async def _fetch_image(client, url, *, size, params=None):
    limit = 256 * 1024 if size == 100 else 2 * 1024 * 1024
    try:
        async with asyncio.timeout(6), client.stream(
            "GET", url, params=params
        ) as response:
            response.raise_for_status()
            if not response.headers.get("content-type", "").lower().startswith("image/"):
                return None
            data = bytearray()
            async for chunk in response.aiter_bytes():
                if len(data) + len(chunk) > limit:
                    return None
                data.extend(chunk)
        with Image.open(BytesIO(data)) as image:
            if max(image.size) > 1024:
                return None
            image.load()
        return bytes(data)
    except (TimeoutError, httpx.HTTPError, OSError, ValueError, Image.DecompressionBombError):
        return None
