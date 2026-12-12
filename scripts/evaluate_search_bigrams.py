"""In-memory FTS5 ablation for the bigrams action in evaluate_agentic_search.py."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from itertools import pairwise


def extra_pairs(text, words, *, mixed_only=False):
    """Only adjacent pairs containing a Han character, without duplicating dictionary terms."""
    known = set(words)
    for run in re.findall(r"[a-z0-9\u3400-\u9fff]+", text.lower()):
        for a, b in pairwise(run):
            if mixed_only and a.isascii() == b.isascii():
                continue
            if (not a.isascii() or not b.isascii()) and a + b not in known:
                yield a + b


def corpus(messages):
    # Hard negatives deliberately contain the same characters in separate words.
    docs = [(m["content"], m["name"]) for m in messages]
    probes = []
    for kind, aliases in (
        ("han", ["糖饼", "茶包", "橘总", "芋圆哥", "大花鱼", "糯米酱", "北城姐", "云吞喵"]),
        ("mixed", ["Q神", "Z哥", "K酱", "小Y", "猫Q", "N2姐", "AI娘", "R7侠"]),
    ):
        for alias in aliases:
            for i in range(8):
                docs.append((f"{alias[0]} 是第{i}组的代号，今天轮到{alias[1:]}了", "成员"))
            docs.append((f"我跟{alias}约好了周末再聊", "成员"))
            probes.append((kind, alias, {len(docs)}))
    for name in dict.fromkeys(m["name"] for m in messages):
        probes.append(("name", name, {i for i, (_, n) in enumerate(docs, 1) if n == name}))
    return docs, probes


def measure(db, docs, probes, *, pairs):
    from src.plugins.llm_chat.memory_index import FTS_SCHEMA, document_tokens, tokens
    from src.plugins.llm_chat.retrieval import _QUERY_STOP_WORDS

    def terms(text, *, query=False):
        words = tokens(text) if query else document_tokens(text)
        return words + list(extra_pairs(text, words, mixed_only=pairs == "mixed")) if pairs else words

    db.execute(FTS_SCHEMA)
    db.executemany(
        "INSERT INTO memory_fts(text,names) VALUES(?,?)",
        [(" ".join(terms(text)), " ".join(terms(name))) for text, name in docs],
    )
    db.execute("INSERT INTO memory_fts(memory_fts) VALUES('optimize')")
    db.execute("CREATE VIRTUAL TABLE vocab USING fts5vocab(memory_fts,'row')")
    scores = {}
    for kind, query, expected in probes:
        words = dict.fromkeys(t for t in terms(query, query=True) if t not in _QUERY_STOP_WORDS)
        match = " OR ".join('"' + t.replace('"', '""') + '"' for t in list(words)[:24])
        ids = [
            row[0]
            for row in db.execute(
                "SELECT rowid FROM memory_fts WHERE memory_fts MATCH ? ORDER BY bm25(memory_fts,1.0,0.4),rowid",
                (match,),
            )
        ]
        score = scores.setdefault(kind, {"queries": 0, "top1": 0, "top8": 0, "candidates": 0})
        score["queries"] += 1
        score["top1"] += bool(expected.intersection(ids[:1]))
        score["top8"] += bool(expected.intersection(ids[:8]))
        score["candidates"] += len(ids)
    return {
        "term_occurrences": db.execute("SELECT sum(cnt) FROM vocab").fetchone()[0],
        "fts_block_bytes": db.execute("SELECT sum(length(block)) FROM memory_fts_data").fetchone()[0],
        "groups": scores,
    }


def compare(messages):
    docs, probes = corpus(messages)
    report = {"documents": len(docs), "scope": "synthetic_fts5_only"}
    for variant, pairs in (("jieba", None), ("jieba_plus_mixed", "mixed"), ("jieba_plus_pairs", "all")):
        with closing(sqlite3.connect(":memory:")) as db:
            report[variant] = measure(db, docs, probes, pairs=pairs)
    return report
