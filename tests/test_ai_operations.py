import hashlib
import io
import tarfile
import json
import runpy
import shutil
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import httpx

from scripts.doctor import diagnose
from scripts.napcat import NapCatClient, NapCatError, connection_config


class DoctorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        source = Path(__file__).resolve().parents[1]
        (self.root / "src/plugins/llm_chat").mkdir(parents=True)
        for name in ("local_embedding.py", "providers.py", "knowledge.py"):
            shutil.copy2(source / "src/plugins/llm_chat" / name, self.root / "src/plugins/llm_chat" / name)
        shutil.copytree(source / "personas", self.root / "personas")

    def diagnose(self, **overrides):
        values = {"MASTER_QQ": "42", "ACCESS_TOKEN": "private-onebot-value",
                  "MODEL_GENERAL": "openai:test-general", "OPENAI_API_KEY": "private-model-value", **overrides}
        with patch("scripts.doctor.importlib.util.find_spec", return_value=object()):
            return diagnose(self.root, values)

    def test_missing_vector_is_warning_and_report_does_not_leak_credentials(self):
        result = self.diagnose()
        self.assertTrue(result["ok"])
        self.assertFalse(result["network_verified"])
        self.assertFalse(result["capabilities"]["vision"])
        self.assertTrue(any(item["status"] == "warning" for item in result["checks"]))
        output = json.dumps(result)
        self.assertNotIn("private-onebot-value", output)
        self.assertNotIn("private-model-value", output)
        self.assertFalse((self.root / "data").exists())

    def test_common_text_tail_and_migration_conflicts_match_runtime(self):
        result = self.diagnose(MODEL_GENERAL="openai:g | openai:backup", MODEL_PARTICIPATION="deepseek:optional")
        self.assertTrue(result["ok"])
        checks = {c["name"]: c["code"] for c in result["checks"]}
        self.assertEqual(checks["MODEL_PARTICIPATION"], "configured_not_network_verified")
        self.assertEqual(checks["MODEL_MEMORY"], "inherits_general")
        self.assertNotIn("MODEL_FALLBACK", checks)
        old = {"MODEL_SUMMARY": "openai:a", "MODEL_IMPORTANT_INFO": "openai:b"}
        result = self.diagnose(**old)
        self.assertFalse(result["ok"])
        self.assertIn("memory_routes_conflict", {c["code"] for c in result["checks"]})
        result = self.diagnose(**old, MODEL_MEMORY="openai:chosen")
        self.assertTrue(result["ok"])
        self.assertIn("legacy_model_routes", {c["code"] for c in result["checks"]})

    def test_shared_text_check_uses_injected_keys_without_leaking_matches(self):
        docs = self.root / "knowledge"
        docs.mkdir()
        marker = "opaque-test-doc-credential"
        (docs / "notes.txt").write_text(marker, encoding="utf-8")
        report = self.diagnose(ZHIHU_ACCESS_SECRET=marker)
        self.assertFalse(report["ok"])
        self.assertNotIn(marker, json.dumps(report))
        self.assertIn("knowledge_document_credential", {r["code"] for r in report["checks"]})
        (docs / "notes.txt").write_text("Set OPENAI_API_KEY before startup", encoding="utf-8")
        self.assertTrue(self.diagnose()["ok"])
        report = self.diagnose(KNOWLEDGE_OVERVIEW=marker, XHS_MCP_TOKEN=marker)
        self.assertFalse(report["ok"])
        self.assertNotIn(marker, json.dumps(report))
        self.assertTrue(self.diagnose(KNOWLEDGE_OVERVIEW=marker, XHS_MCP_TOKEN=marker, KNOWLEDGE_DIR="")["ok"])

    def test_public_archive_is_checked_against_deployment_and_literal_credentials(self):
        archive = self.root / "src/lysbot-public.tar.gz"
        for key in ("private-model-value", "sk-" + "A" * 32, ""):
            source = f"token = {key!r}".encode()
            (self.root / "bot.py").write_bytes(source)
            with tarfile.open(archive, "w:gz", pax_headers={"comment": "1" * 40}) as stream:
                member = tarfile.TarInfo("bot.py")
                member.size = len(source)
                stream.addfile(member, io.BytesIO(source))
            report = self.diagnose()
            self.assertEqual(report["ok"], not key)
            if key:
                self.assertIn("public_source_credential", {r["code"] for r in report["checks"]})
                self.assertNotIn(key, json.dumps(report))

    def test_invalid_provider_and_incompatible_optional_model_are_errors(self):
        result = self.diagnose(MODEL_GENERAL="unknown:example", MODEL_TTS="openai:text-only")
        codes = {item["code"] for item in result["checks"]}
        self.assertFalse(result["ok"])
        self.assertIn("invalid_model_spec", codes)
        self.assertIn("incompatible_model_capability", codes)

    def test_news_dependency_and_example_configuration_are_reported(self):
        result = self.diagnose(ENABLE_DAILY_NEWS_BROADCAST="true", OPENAI_API_KEY="your_api_key")
        codes = {item["code"] for item in result["checks"]}
        self.assertIn("news_dependencies_missing", codes)
        self.assertIn("provider_credentials_missing_or_placeholder", codes)

    def test_optional_decision_model_is_normalized_without_leaking_credentials(self):
        validate = runpy.run_path(str(self.root / "src/plugins/llm_chat/providers.py"))["planner_decision_spec"]
        self.assertEqual(validate(" openai : decision_v3.2-test ", "valid-key"), "openai:decision_v3.2-test")
        for spec, key in ((None, "key"), ("", "key"), ("openai:model", None), ("openai:model", " "),
                          ("openai:model", "your_api_key"), ("openai:your-model", "key"),
                          ("openai:model |", "key"), ("openai:a|openai:b", "key"), ("openai:a/b", "key"),
                          ("cliproxyapi:model", "key"), ("openai:sk-proj-test", "key"),
                          ("openai:misplaced-key", "misplaced-key"), ("openai:.", "key")):
            with self.subTest(spec=spec):
                self.assertIsNone(validate(spec, key))

    def test_decision_check_is_nonblocking_and_does_not_print_bad_inputs(self):
        for raw, key, status, code in (
            ("", "", "ok", "disabled"),
            ("openai:decision-test", "private-model-value", "ok", "configured_not_network_verified"),
            ("openai:decision-test", "", "warning", "planner_decision_unavailable"),
            ("openai:decision-test", "your_api_key", "warning", "planner_decision_unavailable"),
            ("openai:sk-secret-test", "private-model-value", "warning", "planner_decision_unavailable"),
            ("openai:a | openai:b", "private-model-value", "warning", "planner_decision_unavailable"),
        ):
            with self.subTest(code=code):
                result = self.diagnose(MODEL_GENERAL="deepseek:regular", DEEPSEEK_API_KEY="regular-key",
                                       PLANNER_DECISION_MODEL=raw, OPENAI_API_KEY=key)
                self.assertTrue(result["ok"])
                self.assertEqual(result["capabilities"]["planner_decision"], code == "configured_not_network_verified")
                item = next(c for c in result["checks"] if c["name"] == "PLANNER_DECISION_MODEL")
                self.assertEqual((item["status"], item["code"]), (status, code))
                self.assertNotIn("private-model-value", json.dumps(result))
                self.assertNotIn("sk-secret-test", json.dumps(result))


class NapCatOperationsTests(unittest.TestCase):
    def test_connection_configuration_preserves_others_and_is_idempotent(self):
        original = {"network": {"httpServers": [{"name": "other-http"}],
                                "websocketClients": [{"name": "other", "url": "ws://other/"}]},
                    "parseMultMsg": True}
        before = deepcopy(original)
        desired = connection_config(original, "ws://bot:8080/onebot/v11/ws", "onebot-secret")
        self.assertEqual(original, before)
        self.assertEqual(desired["network"]["websocketClients"][0], original["network"]["websocketClients"][0])
        self.assertEqual(desired, connection_config(desired, "ws://bot:8080/onebot/v11/ws", "onebot-secret"))
        self.assertTrue(desired["parseMultMsg"])

    def test_api_authentication_and_config_write_are_verified(self):
        state = {"config": {"network": {"websocketClients": []}}, "writes": 0}

        def transport(request):
            body = json.loads(request.content)
            route = request.url.path
            if route == "/api/auth/login":
                self.assertEqual(body["hash"], hashlib.sha256(b"webui-secret.napcat").hexdigest())
                data = {"Credential": "private-credential"}
            else:
                self.assertEqual(request.headers["Authorization"], "Bearer private-credential")
                if route.endswith("CheckLoginStatus"):
                    data = {"isLogin": True, "coreReady": True, "qrcodeurl": "must-not-return-this"}
                elif route.endswith("SetConfig"):
                    state["config"] = json.loads(body["config"])
                    state["writes"] += 1
                    data = None
                else:
                    data = state["config"]
            return httpx.Response(200, json={"code": 0, "data": data})

        client = NapCatClient("http://napcat:6099", "webui-secret", transport=httpx.MockTransport(transport))
        self.addCleanup(client.close)
        client.login()
        self.assertNotIn("qrcodeurl", client.status())
        self.assertTrue(client.connect("ws://bot:8080/onebot/v11/ws", "onebot-secret")["changed"])
        self.assertFalse(client.connect("ws://bot:8080/onebot/v11/ws", "onebot-secret")["changed"])
        self.assertEqual(state["writes"], 1)

    def test_login_required_prevents_configuration_write(self):
        client = NapCatClient("http://napcat:6099", "webui-secret", transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"code": 0, "data": {"isLogin": False}})
        ))
        self.addCleanup(client.close)
        result = client.connect("ws://bot:8080/onebot/v11/ws", "onebot-secret")
        self.assertEqual(result["needs_user_action"], "scan_in_qq")
        self.assertFalse(result["changed"])

    def test_qr_is_written_privately_without_returning_its_url(self):
        client = NapCatClient("http://napcat:6099", "webui-secret", transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"code": 0, "data": {"qrcode": "https://example.com/login-test"}})
        ))
        self.addCleanup(client.close)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "private/qr.png"
            result = client.qr(output)
            self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertNotIn("https://example.com", json.dumps(result))

    def test_invalid_configuration_is_rejected(self):
        for current, url, token in (([], "ws://bot/", "secret"), ({}, "http://bot/", "secret"),
                                    ({}, "ws://bot/", "replace-with-token")):
            with self.assertRaises(NapCatError):
                connection_config(current, url, token)
