import asyncio
import unittest

import httpx
from unittest.mock import AsyncMock, patch

import nonebot
nonebot.init()

from src.plugins.llm_chat import multimodal, public_net


class _FakeResponse:
    def __init__(self, body=b"", content_type="image/png", redirect=None, declared=None):
        self._body = body
        self._redirect = redirect
        self.is_redirect = bool(redirect)
        self.headers = {"content-type": content_type}
        if redirect:
            self.headers["location"] = redirect
        if declared is not None:
            self.headers["content-length"] = str(declared)

    def raise_for_status(self):
        return None

    async def aiter_bytes(self):
        yield self._body


class _FakeStream:
    def __init__(self, response):
        self.response = response

    async def __aenter__(self):
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    async def __aexit__(self, *exc):
        return False


class _FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def stream(self, method, url, *, headers=None, extensions=None, follow_redirects=True):
        self.requests.append((str(url), dict(headers or {}), dict(extensions or {})))
        return _FakeStream(self.responses.pop(0))


class PublicAddressTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_non_public_destinations(self):
        client = AsyncMock()
        for url in (
            "http://127.0.0.1/x.png",
            "http://localhost/x.png",
            "http://169.254.169.254/latest/meta-data",
            "http://10.0.0.5/x.png",
            "http://[::1]/x.png",
            "file:///etc/passwd",
            "http://user:pass@example.com/x.png",
            "http://example.com:8080/x.png",
            "http://metadata.internal/x.png",
        ):
            with self.assertRaises(ValueError, msg=url):
                await public_net.resolve_public_address(url, client)

    async def test_accepts_public_ip_literal(self):
        address = await public_net.resolve_public_address("https://93.184.216.34/x.png", AsyncMock())
        self.assertEqual(address, "93.184.216.34")

    async def test_dns_answer_must_be_global(self):
        client = AsyncMock()
        with patch.object(public_net.socket, "getaddrinfo",
                          return_value=[(None, None, None, None, ("10.0.0.7", 443))]):
            with self.assertRaises(ValueError):
                await public_net.resolve_public_address("https://evil.example/x.png", client)
        with patch.object(public_net.socket, "getaddrinfo",
                          return_value=[(None, None, None, None, ("93.184.216.34", 443))]):
            self.assertEqual(
                await public_net.resolve_public_address("https://example.com/x.png", client),
                "93.184.216.34",
            )

    async def test_fetch_pins_validated_address_and_keeps_host_identity(self):
        client = _FakeClient([_FakeResponse(body=b"image")])
        with patch.object(public_net.socket, "getaddrinfo",
                          return_value=[(None, None, None, None, ("93.184.216.34", 443))]):
            data, content_type = await public_net.fetch_pinned_bytes(
                "https://example.com/a.png", client=client, max_bytes=64,
            )
        self.assertEqual(data, b"image")
        self.assertEqual(content_type, "image/png")
        requested_url, headers, extensions = client.requests[0]
        self.assertEqual(requested_url, "https://93.184.216.34/a.png")
        self.assertEqual(headers["Host"], "example.com")
        self.assertEqual(extensions["sni_hostname"], "example.com")

    async def test_connect_failure_tries_next_validated_address(self):
        client = _FakeClient([httpx.ConnectError("unavailable"), _FakeResponse(body=b"image")])
        addresses = ["93.184.216.34", "93.184.216.35"]
        with patch.object(public_net, "_public_addresses", AsyncMock(return_value=addresses)):
            data, _ = await public_net.fetch_pinned_bytes("https://example.com/a", client=client, max_bytes=64)
        self.assertEqual(data, b"image")
        self.assertEqual([request[0] for request in client.requests], [f"https://{ip}/a" for ip in addresses])
        self.assertTrue(all(request[2]["sni_hostname"] == "example.com" for request in client.requests))

    async def test_each_redirect_hop_is_revalidated(self):
        client = _FakeClient([_FakeResponse(redirect="http://127.0.0.1/secret")])
        with patch.object(public_net.socket, "getaddrinfo",
                          return_value=[(None, None, None, None, ("93.184.216.34", 443))]):
            with self.assertRaises(ValueError):
                await public_net.fetch_pinned_bytes("https://example.com/a.png", client=client, max_bytes=64)
        self.assertEqual(len(client.requests), 1)

    async def test_size_cap_is_enforced_while_streaming(self):
        client = _FakeClient([_FakeResponse(body=b"x" * 32)])
        stages = []
        with patch.object(public_net.socket, "getaddrinfo",
                          return_value=[(None, None, None, None, ("93.184.216.34", 443))]):
            with self.assertRaises(ValueError):
                await public_net.fetch_pinned_bytes("https://example.com/a.png", client=client, max_bytes=16,
                                                    on_stage=stages.append)
        self.assertEqual(stages, ["resolve", "dns", "request", "headers", "body"])

    async def test_only_verified_fake_ip_answers_are_reused_within_alias_ttl(self):
        resolver = AsyncMock()
        resolver.__aenter__.return_value = resolver
        resolver.get.return_value = httpx.Response(
            200, request=httpx.Request("GET", public_net.DOH_ENDPOINT),
            json={"Status": 0, "Answer": [
                {"type": 5, "data": "cdn.example.com.", "TTL": 5},
                {"type": 1, "data": "93.184.216.34", "TTL": 120},
            ]},
        )
        with (
            patch.dict(public_net._doh_answers, clear=True),
            patch.object(public_net, "monotonic", return_value=100) as now,
            patch.object(public_net.socket, "getaddrinfo",
                         return_value=[(None, None, None, None, ("198.18.0.8", 443))]) as system,
            patch.object(public_net.httpx, "AsyncClient", return_value=resolver),
        ):
            await public_net._public_addresses("https://example.com/first")
            now.return_value = 104
            stages = []
            result = await public_net._public_addresses("https://example.com/second", on_stage=stages.append)
            self.assertEqual(result, ["93.184.216.34"])
            self.assertIn("doh_cache", stages)
            self.assertEqual(resolver.get.await_count, 1)
            now.return_value = 105
            await public_net._public_addresses("https://example.com/third")
            self.assertEqual(resolver.get.await_count, 2)
            system.return_value = [(None, None, None, None, ("10.0.0.1", 443))]
            with self.assertRaisesRegex(ValueError, "non_public_address"):
                await public_net._public_addresses("https://example.com/private")
            self.assertEqual(system.call_count, 4)

    async def test_same_host_concurrent_downloads_share_dns_and_doh_across_cancellation(self):
        entered, release = asyncio.Event(), asyncio.Event()
        first_stages, second_stages = [], []
        client = _FakeClient([_FakeResponse(body=b"second"), _FakeResponse(body=b"third")])

        async def lookup(*args, **kwargs):
            entered.set()
            await release.wait()
            return httpx.Response(200, request=httpx.Request("GET", public_net.DOH_ENDPOINT),
                                  json={"Status": 0, "Answer": [{"type": 1, "data": "93.184.216.34"}]})

        resolver = AsyncMock()
        resolver.__aenter__.return_value = resolver
        resolver.get.side_effect = lookup

        async def download(name, stages):
            return await public_net.fetch_pinned_bytes(f"https://example.com/{name}", client=client,
                                                        max_bytes=64, on_stage=stages.append)

        with (
            patch.object(public_net.socket, "getaddrinfo",
                         return_value=[(None, None, None, None, ("198.18.0.8", 443))]) as system,
            patch.object(public_net.httpx, "AsyncClient", return_value=resolver),
        ):
            first = asyncio.create_task(download("first", first_stages))
            await asyncio.wait_for(entered.wait(), 2)
            second = asyncio.create_task(download("second", second_stages))
            await asyncio.sleep(0)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            resolver.__aexit__.assert_not_awaited()
            release.set()
            self.assertEqual((await second)[0], b"second")
            system.assert_called_once()
            resolver.get.assert_awaited_once()
            self.assertEqual(first_stages, ["resolve", "dns", "doh"])
            self.assertEqual(second_stages, ["resolve", "doh", "request", "headers", "body"])
            self.assertEqual(client.requests[0][0], "https://93.184.216.34/second")
            self.assertEqual((await download("third", []))[0], b"third")
            self.assertEqual(system.call_count, 2)  # no caching across non-overlapping requests
            self.assertEqual(resolver.get.await_count, 2)
            self.assertFalse(public_net._lookups)

    async def test_download_diagnostics_keep_dns_and_doh_times_without_url(self):
        async def fetch(url, *, on_stage, **kwargs):
            on_stage("dns")
            on_stage("doh")
            raise TimeoutError()

        with (
            patch.object(public_net, "fetch_pinned_bytes", side_effect=fetch),
            patch.object(multimodal.httpx, "AsyncClient", return_value=AsyncMock()),
            patch.object(multimodal.logger, "warning") as warning,
        ):
            self.assertIsNone(await multimodal._download_image_uncached("https://example.com/private.png"))
        logged = warning.call_args.args[0]
        for field in ("stage=doh", "error_type=TimeoutError", "dns_ms=", "doh_ms=", "total_ms="):
            self.assertIn(field, logged)
        self.assertNotIn("private.png", logged)

    async def test_shared_lookup_rejects_mixed_doh_answer_without_starting_fetch(self):
        resolver = AsyncMock()
        resolver.__aenter__.return_value = resolver
        resolver.get.return_value = httpx.Response(200, request=httpx.Request("GET", public_net.DOH_ENDPOINT),
                                                   json={"Status": 0, "Answer": [
                                                       {"type": 1, "data": "93.184.216.34"},
                                                       {"type": 1, "data": "10.0.0.1"}]})
        client = _FakeClient([])
        with (
            patch.object(public_net.socket, "getaddrinfo",
                         return_value=[(None, None, None, None, ("198.18.0.8", 443))]),
            patch.object(public_net.httpx, "AsyncClient", return_value=resolver),
        ):
            results = await asyncio.gather(*(public_net.fetch_pinned_bytes(
                f"https://example.com/{name}", client=client, max_bytes=64) for name in ("a", "b")),
                return_exceptions=True)
        self.assertEqual([str(error) for error in results], ["no_public_dns_answer"] * 2)
        resolver.get.assert_awaited_once()
        self.assertFalse(client.requests)
        self.assertFalse(public_net._lookups)
