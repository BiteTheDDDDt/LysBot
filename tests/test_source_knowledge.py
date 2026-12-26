"""Exercise source lookup using only a synthetic build and a temporary knowledge directory."""

import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nonebot

nonebot.init()

from src.plugins.llm_chat import knowledge, tools
from src.plugins.llm_chat.config import config, get_tool_usage_prompt

MODULE = "src/plugins/llm_chat/answers.py"
CODE = "# 前置说明\n" * 820 + "async def answer_topic():\n    return '原文'\n" + "# 说明\n" * 100


class SourceKnowledgeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.project = root / "project"
        self.archive = root / "source.tar.gz"
        docs = root / "knowledge"
        docs.mkdir()
        (docs / "project.md").write_bytes(b"# Project\n")
        self.store = knowledge.KnowledgeStore(docs)
        self.enterContext(patch.object(config, "knowledge_dir", str(docs)))
        self.enterContext(patch.object(knowledge, "PROJECT_ROOT", self.project))
        self.enterContext(patch.object(knowledge, "SOURCE_ARCHIVE", self.archive))
        self.addCleanup(knowledge.source_catalog.cache_clear)
        self.files = {"bot.py": "from answers import answer_topic\n", MODULE: CODE}
        self.build()

    def build(self, revision="a" * 40, *, extra=()):
        with tarfile.open(self.archive, "w:gz", pax_headers={"comment": revision}) as archive:
            for name, text in self.files.items():
                path = self.project / name
                path.parent.mkdir(parents=True, exist_ok=True)
                data = text.encode()
                path.write_bytes(data)
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
            for entry in extra:
                archive.addfile(entry)
        knowledge.source_catalog.cache_clear()

    def test_directory_is_separate_and_can_page_by_file(self):
        self.assertEqual([item["path"] for item in self.store.search()["items"]], ["project.md"])
        first = self.store.search(scope="source", limit=1)
        second = self.store.search(scope="source", limit=1, offset=first["next_offset"])
        self.assertEqual({i["path"] for i in first["items"] + second["items"]}, set(self.files))
        self.assertIsNone(second["next_offset"])
        self.assertEqual(self.store.search("answers.py", scope="source")["items"][0]["path"], MODULE)
        self.assertEqual(self.store.search(scope="../src")["status"], "invalid_arguments")

    def test_definition_beats_import_and_read_starts_near_the_hit(self):
        hit = self.store.search("answer_topic", scope="source")["items"][0]
        self.assertEqual(hit["path"], MODULE)
        self.assertEqual((hit["kind"], hit["provenance"]), ("knowledge", "project_source"))
        self.assertGreater(hit["read_offset"], 0)
        result = self.store.read(hit["document_id"], offset=hit["read_offset"])
        body = result["items"][0]
        self.assertIn("async def answer_topic", body["excerpt"])
        self.assertTrue(body["permalink"].endswith("/" + "a" * 40 + "/" + MODULE + "#L821"))
        self.assertNotIn("permalink", hit)
        scoped = self.store.search("answers.py answer_topic", scope="source")
        self.assertEqual([i["path"] for i in scoped["items"]], [MODULE])
        self.assertIn("return '原文'", body["excerpt"])
        for item, state in ((hit, "search_snippet"), (body, "original")):
            self.assertLessEqual(item["location"]["line_start"], 821)
            self.assertGreaterEqual(item["location"]["line_end"], 821)
            self.assertEqual(item["read_state"], state)
            self.assertEqual(item["commit"], "a" * 40)
            fresh = knowledge.refresh_evidence(item)
            self.assertEqual(fresh["read_state"], state)
            self.assertEqual(fresh["excerpt"], item["excerpt"])
        self.build("b" * 40)
        self.assertIsNone(knowledge.refresh_evidence(body))
        self.files[MODULE] = "async def answer_topic():\n    return '新版'\n"
        self.build("c" * 40)
        self.assertFalse(self.store.read(hit["document_id"])["items"])
        self.assertIsNone(knowledge.refresh_evidence(body))

    def test_only_public_python_matching_the_build_is_visible(self):
        self.files.update({name: "PRIVATE" for name in (
            "extensions/custom.py", "scripts/local.py", "data/runtime.py", ".env", "src/notes.txt",
        )})
        link = tarfile.TarInfo("src/linked.py")
        link.type, link.linkname = tarfile.SYMTYPE, "../extensions/custom.py"
        self.build(extra=[link])
        (self.project / link.name).write_bytes(b"PRIVATE")
        (self.project / "src/untracked.py").write_bytes(b"PRIVATE")
        result = self.store.search(scope="source")
        self.assertEqual({item["path"] for item in result["items"]}, {"bot.py", MODULE})
        self.assertNotIn("PRIVATE", json.dumps(result))
        self.assertFalse(self.store.search("PRIVATE", scope="source")["items"])
        for name in ("src/untracked.py", "extensions/custom.py", "src/../extensions/custom.py",
                     link.name, "../.env", str(self.project / MODULE)):
            with self.subTest(name=name):
                forged = knowledge.Document(name, "PRIVATE", hashlib.sha256(b"PRIVATE").hexdigest())
                self.assertFalse(self.store.read(forged.id)["items"])
        self.assertFalse(self.store.read(MODULE)["items"])

    def test_runtime_rechecks_edits_and_hides_unsafe_snapshot(self):
        secret = "opaque-knowledge-credential"
        with patch.object(knowledge, "runtime_credentials", return_value=(secret,)):
            store = knowledge.KnowledgeStore(self.store.root)
            doc = store.search()["items"][0]
            (store.root / "project.md").write_text(secret, encoding="utf-8")
            self.assertFalse(store.search()["items"])
            self.assertFalse(store.read(doc["document_id"])["items"])
            self.files[MODULE] += "# " + secret
            self.build()
            self.assertFalse(store.search(scope="source")["items"])

    def test_mixed_deployment_disables_the_entire_snapshot(self):
        bot = self.store.search("bot.py", scope="source")["items"][0]
        (self.project / MODULE).write_bytes(b"PRIVATE")
        knowledge.source_catalog.cache_clear()
        result = self.store.search(scope="source")
        self.assertEqual(result["status"], "unavailable")
        self.assertFalse(result["items"])
        self.assertFalse(self.store.read(bot["document_id"])["items"])
        self.assertIsNone(knowledge.refresh_evidence(bot))

    def test_link_on_disk_is_excluded_even_when_its_contents_match(self):
        original = self.project / MODULE
        target = self.project.parent / "outside.py"
        original.rename(target)
        try:
            original.symlink_to(target)
        except OSError:
            self.skipTest("symlink creation unavailable")
        result = self.store.search(scope="source")
        self.assertEqual(result["status"], "unavailable")
        self.assertFalse(result["items"])

    def test_missing_archive_does_not_enable_a_filesystem_fallback(self):
        self.build("not-a-commit")
        self.assertEqual(self.store.search(scope="source")["status"], "unavailable")
        self.archive.unlink()
        knowledge.source_catalog.cache_clear()
        self.assertFalse(self.store.search("answer_topic", scope="source")["items"])
        self.assertEqual(self.store.search()["items"][0]["path"], "project.md")

    def test_offer_source_only_when_the_snapshot_is_valid(self):
        def fields():
            return next(t["function"]["parameters"]["properties"] for t in tools.get_chat_tools()
                        if t["function"]["name"] == "search_knowledge")
        self.assertIn("source", fields()["scope"]["enum"])
        self.assertIn("scope=source", get_tool_usage_prompt())
        self.archive.unlink()
        knowledge.source_catalog.cache_clear()
        self.assertNotIn("scope", fields())
        self.assertNotIn("scope=source", get_tool_usage_prompt())

    async def test_existing_tools_respect_the_knowledge_switch(self):
        args = {"query": "answer_topic", "scope": "source"}
        search = json.loads(await tools.execute_tool("search_knowledge", args))
        hit = search["items"][0]
        read = {"document_id": hit["document_id"], "offset": hit["read_offset"]}
        result = json.loads(await tools.execute_tool("read_knowledge", read))
        self.assertIn("async def answer_topic", result["items"][0]["excerpt"])
        with patch.object(config, "knowledge_dir", ""):
            for name, payload in (("search_knowledge", args), ("read_knowledge", read)):
                disabled = json.loads(await tools.execute_tool(name, payload))
                self.assertEqual(disabled["status"], "unavailable")
            self.assertIsNone(knowledge.refresh_evidence(hit))
