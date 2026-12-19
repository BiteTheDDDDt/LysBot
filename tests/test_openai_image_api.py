import base64
import os
import unittest
from unittest.mock import patch

import httpx
import nonebot

nonebot.init()

from src.plugins.llm_chat import image_generation as images
from src.plugins.llm_chat import llm_logger
from src.plugins.llm_chat.config import config
from src.plugins.llm_chat.diagnostics import api_failure, error_summary


class OpenAIImageAPITests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_edit_keeps_originals_and_switches_credentials_on_fallback(self):
        original = b"\x89PNG\r\n\x1a\noriginal"
        encoded = base64.b64encode(original).decode("ascii")
        requests = []

        def respond(request):
            requests.append(request)
            if len(requests) == 1:
                return httpx.Response(401, json={"error": {
                    "code": "invalid_api_key", "message": "incorrect API key: secret-echo",
                }})
            return httpx.Response(200, json={"data": [{"b64_json": encoded}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with (
                patch.dict(os.environ, {"MODEL_IMAGE_GEN": "openai:gpt-image-2.6-sunburst | cliproxyapi:gpt-image-2"}),
                patch.object(config, "openai_api_key", "direct-key"),
                patch.object(config, "openai_base_url", "https://api.openai.com/v1"),
                patch.object(config, "cliproxyapi_api_key", "proxy-key"),
                patch.object(config, "cliproxyapi_base_url", "https://proxy.test/v1"),
                patch.object(images, "_daily_usage", {"date": "", "count": 0}),
                patch.object(llm_logger, "finish_call") as finish,
                patch.object(images.logger, "warning") as warning,
            ):
                result = await images.generate_image("edit", client=client, reference_images=[encoded])

        self.assertEqual(result.model_spec, "cliproxyapi:gpt-image-2")
        self.assertEqual([(r.url.host, r.headers["authorization"]) for r in requests], [
            ("api.openai.com", "Bearer direct-key"), ("proxy.test", "Bearer proxy-key"),
        ])
        for request in requests:
            self.assertEqual(request.url.path, "/v1/images/edits")
            self.assertIn(b'name="image[]"', request.content)
            self.assertIn(original, request.content)
        error = finish.call_args_list[0].kwargs["error"]
        self.assertEqual(api_failure(error, operation="image.generate")["code"], "authentication_failed")
        self.assertIn("HTTP 401", error_summary(error))
        self.assertNotIn("secret-echo", error_summary(error))
        self.assertNotIn("secret-echo", str(warning.call_args_list))
