"""Retrieve a QQ profile picture for a verified account."""
import asyncio
from io import BytesIO

import httpx
from PIL import Image


async def fetch_qq_avatar(client: httpx.AsyncClient, user_id: int, *, size: int) -> bytes | None:
    limit = 256 * 1024 if size == 100 else 2 * 1024 * 1024
    try:
        async with asyncio.timeout(6), client.stream(
            "GET", "https://q1.qlogo.cn/g", params={"b": "qq", "nk": user_id, "s": size}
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
