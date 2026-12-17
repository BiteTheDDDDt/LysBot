"""Read local model usage as JSON without starting LysBot or running migrations."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

TOKENS = ("prompt_tokens", "completion_tokens", "total_tokens")
FIELDS = ("ts", "role", "caller", "success", *TOKENS, "usage_known",
          "cached_tokens", "api_steps", "tool_rounds", "context_chars")


class Usage:
    def __init__(self):
        self.counts = Counter(calls=0, failures=0, unknown_usage_calls=0, cache_calls=0,
                              step_calls=0, context_calls=0)
        self.chars = Counter()

    def add(self, row, chars):
        counts = self.counts
        counts["calls"] += 1
        counts["failures"] += row.get("success") == 0
        for key in TOKENS:
            counts[key] += row.get(key) or 0
        # Match the database migration for historical rows that predate usage_known.
        known = row.get("usage_known", any(row.get(k) for k in TOKENS))
        counts["unknown_usage_calls"] += not known
        cached, prompt = row.get("cached_tokens"), row.get("prompt_tokens")
        if known and cached is not None and prompt is not None and 0 <= cached <= prompt:
            counts["cache_calls"] += 1
            counts["cached_tokens"] += cached
            counts["cache_prompt_tokens"] += prompt
        if row.get("api_steps") is not None:
            counts["step_calls"] += 1
        for key in ("api_steps", "tool_rounds"):
            if row.get(key) is not None:
                counts[key] += row[key]
        if chars:
            counts["context_calls"] += 1
            self.chars.update(chars)

    def report(self):
        counts = self.counts
        prompt = counts["cache_prompt_tokens"]
        return {
            **counts,
            **{key: counts[key] for key in TOKENS},
            **{key: counts.get(key) for key in ("api_steps", "tool_rounds", "cached_tokens", "cache_prompt_tokens")},
            "cache_ratio": round(counts["cached_tokens"] / prompt, 6) if prompt else None,
            "context_chars": dict(self.chars.most_common()) or None,
        }


def report(path: Path, since: datetime, until: datetime) -> dict:
    totals = Usage()
    groups = {"by_day": defaultdict(Usage), "by_role": defaultdict(Usage), "by_caller": defaultdict(Usage)}
    bounds = since.isoformat(), until.isoformat()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(llm_usage)")}
        if not {"ts", "role", "total_tokens"} <= columns:
            raise ValueError("llm_usage table not found or incompatible")
        fields = [key for key in FIELDS if key in columns]
        query = f"SELECT {', '.join(fields)} FROM llm_usage WHERE ts >= ? AND ts < ?"
        for values in db.execute(query, bounds):
            row = dict(zip(fields, values))
            chars = None
            if raw := row.get("context_chars"):
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        chars = {k: v for k, v in parsed.items() if type(v) is int and v >= 0}
                except ValueError:
                    pass
            role = row["role"] or "_unknown_"
            totals.add(row, chars)
            groups["by_day"][row["ts"][:10]].add(row, chars)
            groups["by_role"][role].add(row, chars)
            groups["by_caller"][role, row.get("caller") or "_unknown_"].add(row, chars)
    result = {"schema_version": 1, "ok": True, "since": bounds[0], "until": bounds[1], "totals": totals.report()}
    for name, group in groups.items():
        rows = []
        for key, usage in group.items():
            label = {"role": key[0], "caller": key[1]} if name == "by_caller" else {name[3:]: key}
            rows.append({**label, **usage.report()})
        sort_key = "day" if name == "by_day" else "total_tokens"
        result[name] = sorted(rows, key=lambda row: row[sort_key], reverse=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = os.environ.get("LLM_CHAT_DATABASE_PATH") or Path(os.environ.get("LLM_CHAT_DATA_DIR", "data")) / "history.db"
    parser.add_argument("--db", type=Path, default=default)
    window = parser.add_mutually_exclusive_group()
    window.add_argument("--days", type=int, default=7, help="rolling days, default 7")
    window.add_argument("--since", type=datetime.fromisoformat, help="inclusive ISO date or timestamp")
    args = parser.parse_args()
    try:
        if args.days < 1:
            raise OverflowError
        now = datetime.now()  # noqa: DTZ005 - llm_usage.ts stores local wall time without an offset.
        since = args.since or now - timedelta(days=args.days)
        if since.tzinfo is not None:
            since = since.astimezone().replace(tzinfo=None)
        result = report(args.db, since, now)
    except OverflowError:
        result = {"schema_version": 1, "ok": False, "code": "invalid_window",
                  "hint": "Use a positive --days or a valid --since timestamp"}
    except (sqlite3.Error, OSError, ValueError):
        result = {"schema_version": 1, "ok": False, "code": "usage_unavailable",
                  "hint": "Check the --db path, read permissions and llm_usage schema"}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
