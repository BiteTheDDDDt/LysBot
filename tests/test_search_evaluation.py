import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import aiosqlite
import nonebot

from scripts.evaluate_agentic_search import CHANNELS, SID, prepare_vectors, retrieve
from scripts.evaluate_search_bigrams import extra_pairs

nonebot.init()

from src.plugins.llm_chat import local_embedding
from src.plugins.llm_chat.memory_index import MemoryIndex
from src.plugins.llm_chat.memory_schema import initialize_schema
from src.plugins.llm_chat.retrieval import HistorySearch


class OfflineEvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_comparisons_run_only_the_requested_channels(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / "eval.db"
            async with aiosqlite.connect(database) as db:
                await initialize_schema(db)
                await db.execute(
                    "INSERT INTO messages_detail(session_id,role,content,timestamp) VALUES(?,'user','显卡','2026-08-01')",
                    (SID,),
                )
                await db.commit()
            index = MemoryIndex(database)
            self.assertTrue(await asyncio.to_thread(index._project_one))
            case = {"kind": "exact", "seed_query": "显卡", "expected_ids": [1]}
            search = HistorySearch(database)
            with patch.object(local_embedding, "model_directory", return_value=Path(tmp)):
                self.assertEqual((await prepare_vectors(index))["vector_status"], "missing_model")
            fallback = await retrieve(search, case, "hybrid")
            self.assertEqual(fallback["error"], "vector_unavailable_or_empty")
            self.assertIsNone(fallback["source_recall_at_8"])
            with (
                patch("scripts.evaluate_agentic_search.model_installed", return_value=True),
                patch.object(local_embedding, "encode_local", AsyncMock(return_value=[[1.0] + [0.0] * 511])),
            ):
                self.assertEqual((await prepare_vectors(index))["vectors"], 1)
                for variant, channels in {
                    "like": {"original_messages"},
                    "fts": {"fts"},
                    "semantic": {"vector"},
                    "hybrid": {"original_messages", "fts", "vector"},
                }.items():
                    with self.subTest(variant=variant):
                        search.lexical_sources = CHANNELS.get(variant, HistorySearch.lexical_sources)
                        record = await retrieve(search, case, variant)
                        self.assertEqual(set(record["candidate_counts"]), channels)
                        self.assertEqual(record["source_recall_at_8"], 1)

    def test_pairs_preserve_boundaries_and_skip_existing_terms(self):
        self.assertEqual(list(extra_pairs("山茶花 Q哥 N2姐 星 星", ["山茶"])), ["茶花", "q哥", "2姐"])
        self.assertEqual(list(extra_pairs("山茶花 Q哥", [], mixed_only=True)), ["q哥"])
