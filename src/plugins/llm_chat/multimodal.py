"""多模态消息处理"""
import asyncio
import base64
import time
from collections import OrderedDict
from typing import List, Optional, Tuple
import httpx
from nonebot import logger

from .config import config


_download_cache: OrderedDict[str, bytes] = OrderedDict()
_download_pending: dict[str, asyncio.Task[Optional[bytes]]] = {}
_download_semaphore = asyncio.Semaphore(max(1, int(config.image_download_concurrency)))


def _download_cache_limit() -> int:
    try:
        return max(0, int(config.image_download_cache_size))
    except Exception:
        return 256


def _get_cached_download(url: str) -> Optional[bytes]:
    if not url or _download_cache_limit() <= 0:
        return None
    cached = _download_cache.get(url)
    if cached is not None:
        _download_cache.move_to_end(url)
    return cached


def _remember_download(url: str, image_data: bytes) -> None:
    limit = _download_cache_limit()
    if not url or not image_data or limit <= 0:
        return
    _download_cache[url] = image_data
    _download_cache.move_to_end(url)
    while len(_download_cache) > limit or sum(map(len, _download_cache.values())) > max(1, int(config.image_download_cache_max_bytes)):
        _download_cache.popitem(last=False)


async def _download_image_uncached(url: str) -> Optional[bytes]:
    stage = "queue"
    started = changed = time.monotonic()
    elapsed = {}

    def set_stage(value: str) -> None:
        nonlocal stage, changed
        now = time.monotonic()
        elapsed[stage] = elapsed.get(stage, 0.0) + now - changed
        changed = now
        stage = value

    def timings() -> str:
        set_stage(stage)
        return " ".join(f"{key}_ms={elapsed.get(key, 0) * 1000:.0f}" for key in ("queue", "dns", "doh")) + (
            f" doh_cached={int('doh_cache' in elapsed)} total_ms={(changed - started) * 1000:.0f}")

    try:
        # Incoming image URLs are user-controlled: resolve and pin a public
        # address so loopback/link-local/private targets are never fetched.
        from .public_net import fetch_pinned_bytes

        limit = max(1, int(config.image_download_max_bytes))
        async with asyncio.timeout(30), _download_semaphore, httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=5.0), trust_env=False) as client:
            data, _ = await fetch_pinned_bytes(
                url,
                client=client,
                max_bytes=limit,
                content_type_prefixes=("image/", "application/octet-stream"),
                headers={"User-Agent": "Mozilla/5.0 (compatible; QQBot/1.0)"},
                on_stage=set_stage,
            )
            if not data:
                raise ValueError("empty_image")
            logger.debug(f"[multimodal] 图片下载完成 {timings()}")
            return data
    except Exception as error:
        status = f" status={error.response.status_code}" if isinstance(error, httpx.HTTPStatusError) else ""
        logger.warning(f"[multimodal] 图片下载失败 stage={stage} error_type={type(error).__name__}{status} {timings()}")
        return None

async def download_image(url: str) -> Optional[bytes]:
    """下载图片，按 URL 做内存缓存并合并并发请求。"""
    cached = _get_cached_download(url)
    if cached is not None:
        logger.debug(f"[multimodal] 命中图片下载缓存 url={url}")
        return cached

    task = _download_pending.get(url)
    if task is None:
        async def fetch():
            try:
                data = await _download_image_uncached(url)
                if data:
                    _remember_download(url, data)
                return data
            finally:
                if _download_pending.get(url) is asyncio.current_task():
                    _download_pending.pop(url, None)
        task = asyncio.create_task(fetch(), name="image-download")
        _download_pending[url] = task
    # One cancelled message must not cancel a download shared by other messages.
    return await asyncio.shield(task)


async def close_downloads() -> None:
    tasks = list(_download_pending.values())
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    _download_pending.clear()
    _download_cache.clear()


async def get_image_base64(url: str) -> Optional[str]:
    """从URL获取图片的base64编码"""
    image_data = await download_image(url)
    if image_data:
        return base64.b64encode(image_data).decode("ascii")
    return None


async def process_image_urls(urls: List[str]) -> List[Tuple[str, str]]:
    """批量处理图片URL，返回 (url, base64) 列表。"""
    selected = list(dict.fromkeys(urls))[:max(1, int(config.incoming_images_limit))]
    encoded = await asyncio.gather(*(get_image_base64(url) for url in selected))
    return [(url, b64) for url, b64 in zip(selected, encoded) if b64]
