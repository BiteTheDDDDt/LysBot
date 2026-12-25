import base64
import os
import time
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

import nonebot
from PIL import Image

nonebot.init()

from src.plugins.llm_chat import memes, models, vision_cache

_REPLY = '一只猫。\n{"is_meme":false,"topic":null,"random_eligible":false,"text_sentence_count":0}'


class VisionCacheTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "vision.sqlite3"
        self.enterContext(patch.object(vision_cache, "_PATH", self.path))
        self.enterContext(patch.object(models.ModelManager, "_instance", None))
        self.enterContext(patch.object(models.ModelManager, "_vision_cache_limit", return_value=5))
        self.generate = self.enterContext(
            patch.object(
                models.ModelManager,
                "_chat_with_images_impl",
                AsyncMock(return_value=_REPLY),
            )
        )

    async def test_reuse_across_restart_is_scoped_and_read_only(self):
        session = "group_1234567"
        original = "test-original-image-data"
        manager = models.ModelManager()
        self.assertEqual(await manager.describe_image(original, session), "一只猫。")
        stored = self.path.read_bytes()
        self.assertNotIn(original.encode(), stored)
        self.assertNotIn(session.encode(), stored)
        models.ModelManager._instance = None
        manager = models.ModelManager()
        with patch.object(vision_cache, "write") as write:
            analysis = await manager._get_image_analysis(original, session_id=session, caller="meme")
            self.assertEqual(analysis["description"], "一只猫。")
            write.assert_not_called()
        self.generate.assert_awaited_once()
        await manager.describe_image(original, "group_2")
        with patch.dict(os.environ, MODEL_VISION="changed"):
            await manager.describe_image(original, session)
        with patch.object(memes, "VISION_PROMPT", "new prompt"):
            await manager.describe_image(original, session)
        self.assertEqual(self.generate.await_count, 4)

    async def test_private_or_disabled_cache_never_writes(self):
        manager = models.ModelManager()
        for sid in ("private_1", "private_2", "_unknown_"):
            await manager.describe_image("same", sid)
            await manager.describe_image("same", sid)
        with patch.object(manager, "_vision_cache_limit", return_value=0):
            await manager.describe_image("same", "group_1")
            await manager.describe_image("same", "group_1")
        self.assertEqual(self.generate.await_count, 5)
        self.assertFalse(self.path.exists())

    async def test_retry_after_empty_malformed_and_error_results(self):
        manager = models.ModelManager()
        self.generate.side_effect = [TimeoutError, "", "missing metadata", _REPLY.splitlines()[1], _REPLY]
        with self.assertRaises(TimeoutError):
            await manager.describe_image("same", "group_1")
        for _ in range(3):
            await manager.describe_image("same", "group_1")
        self.assertFalse(self.path.exists())
        self.assertEqual(await manager.describe_image("same", "group_1"), "一只猫。")
        self.assertTrue(self.path.exists())

    async def test_expiry_and_size_bound(self):
        manager = models.ModelManager()
        with patch.object(vision_cache, "LIFETIME", -1):
            await manager.describe_image("a", "group_1")
        with patch.object(vision_cache, "_MAX_ENTRIES", 2):
            for name in "abc":
                await manager.describe_image(name, "group_1")
        self.assertEqual(self.generate.await_count, 4)
        self.assertIsNone(vision_cache.read(vision_cache.cache_key("a", "group_1")))
        self.assertIsNotNone(vision_cache.read(vision_cache.cache_key("b", "group_1")))
        self.assertIsNotNone(vision_cache.read(vision_cache.cache_key("c", "group_1")))
        before = self.path.read_bytes()
        vision_cache.write(
            "oversized", time.time() + 60, {"description": "图" * 3000, "is_meme": False, "random_eligible": False}
        )
        self.assertEqual(self.path.read_bytes(), before)

    async def test_unavailable_disk_does_not_break_recognition(self):
        self.path.write_bytes(b"not a database")
        self.assertEqual(await models.ModelManager().describe_image("same", "group_1"), "一只猫。")

    async def test_background_can_reuse_a_full_result_after_restart(self):
        manager = models.ModelManager()
        await manager.describe_image("full", "group_1")
        models.ModelManager._instance = None
        with patch.object(vision_cache, "compact_preview", return_value=True):
            found = await models.ModelManager()._get_image_analysis(
                "full", session_id="group_1", caller="test", background=True,
            )
        self.assertEqual(found["description"], "一只猫。")
        self.generate.assert_awaited_once()


class VisionPreviewTests(unittest.IsolatedAsyncioTestCase):
    def encoded(self, size, fmt="JPEG"):
        with Image.new("RGB", size) as image, BytesIO() as buffer:
            image.save(buffer, fmt)
            return base64.b64encode(buffer.getvalue()).decode()

    async def test_reduction_only_for_recognition_of_large_photos(self):
        original = self.encoded((3840, 2160))
        manager = models.ModelManager()
        with patch.object(manager, "_chat_with_images_candidates", AsyncMock(return_value=_REPLY)) as send:
            await manager._analyze_image_for_meme_uncached(original, session_id="group_1", caller="test")
            reduced = send.await_args.args[1][0]
            with Image.open(BytesIO(base64.b64decode(reduced))) as image:
                self.assertEqual(image.size, (2304, 1296))
            await manager._chat_with_images_impl([], [original])
            self.assertEqual(send.await_args.args[1], [original])
        for source in (self.encoded((600, 450)), self.encoded((600, 3500)), self.encoded((900, 4500), "PNG")):
            self.assertEqual(vision_cache.recognition_copy(source), source)
            self.assertFalse(vision_cache.compact_preview(source))

    async def test_large_screenshots_are_reduced_only_in_the_background(self):
        for fmt, size in (("PNG", (3200, 1800)), ("JPEG", (1440, 5760)), ("PNG", (4300, 1200))):
            with self.subTest(fmt=fmt, size=size):
                source = self.encoded(size, fmt)
                self.assertTrue(vision_cache.compact_preview(source))
                self.assertEqual(vision_cache.recognition_copy(source), source)
                with patch.object(models.ModelManager, "_instance", None):
                    manager = models.ModelManager()
                with patch.object(manager, "_chat_with_images_candidates", AsyncMock(return_value=_REPLY)) as send:
                    await manager._get_image_analysis(source, session_id="private_2", caller="test", background=True)
                    reduced = send.await_args.args[1][0]
                    with Image.open(BytesIO(base64.b64decode(reduced))) as image:
                        self.assertEqual(image.format, fmt)
                        self.assertLess(max(image.size), max(size))
                        self.assertGreaterEqual(min(image.size), 960)
                        self.assertAlmostEqual(image.width / image.height, size[0] / size[1], places=2)
                    await manager._get_image_analysis(source, session_id="private_2", caller="test")
                    self.assertEqual(send.await_args.args[1], [source])

    async def test_animated_png_is_never_flattened(self):
        with Image.new("RGB", (2400, 1350)) as first, Image.new("RGB", first.size, "blue") as second, BytesIO() as buf:
            first.save(buf, "PNG", save_all=True, append_images=[second])
            source = base64.b64encode(buf.getvalue()).decode()
        self.assertFalse(vision_cache.compact_preview(source))
        self.assertEqual(vision_cache.recognition_copy(source, compact=True), source)

    async def test_background_photo_does_not_replace_interactive_input_or_cache(self):
        original = self.encoded((2560, 1440))
        with patch.object(models.ModelManager, "_instance", None):
            manager = models.ModelManager()
        with (
            patch.object(manager, "_vision_cache_limit", return_value=10),
            patch.object(manager, "_chat_with_images_candidates", AsyncMock(return_value=_REPLY)) as send,
        ):
            for background in (True, True, False, True):
                await manager._get_image_analysis(original, session_id="private_2",
                                                  caller="test", background=background)
        self.assertEqual(send.await_count, 2)
        with Image.open(BytesIO(base64.b64decode(send.await_args_list[0].args[1][0]))) as image:
            self.assertEqual(image.size, (1792, 1008))
        self.assertEqual(send.await_args_list[1].args[1], [original])
