"""Retrieve a QQ profile picture for a verified account or the current group."""
import asyncio
from io import BytesIO

import httpx
from PIL import Image


async def fetch_qq_avatar(client: httpx.AsyncClient, qq_id: int, *, size: int, group: bool = False) -> bytes | None:
    limit = 256 * 1024 if size == 100 else 2 * 1024 * 1024
    url = f"https://p.qlogo.cn/gh/{qq_id}/{qq_id}/{size}" if group else "https://q1.qlogo.cn/g"
    params = None if group else {"b": "qq", "nk": qq_id, "s": size}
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
