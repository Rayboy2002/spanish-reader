"""SQLite cache for glosses, translations and deep explanations (WAL, ~0 ms reads), plus a
per-day ledger of online (DeepSeek / Google / OpenRouter) usage and cost, and the answers of the web
dictionaries (bridge/web.py)."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path


def make_key(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()


def usage_counts(usage: dict | None) -> tuple[int, int, int, int]:
    """(cached input, uncached input, output incl. thinking, thinking) tokens from a usage block of
    DeepSeek (prompt_cache_hit/miss_tokens), Google or OpenRouter (prompt_tokens_details.cached_tokens)."""
    u = usage or {}
    prompt = u.get("prompt_tokens") or 0
    hit = u.get("prompt_cache_hit_tokens")
    if hit is None:
        hit = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    miss = u.get("prompt_cache_miss_tokens")
    if miss is None:
        miss = max(0, prompt - hit)
    out = u.get("completion_tokens") or 0
    total = u.get("total_tokens") or 0
    if total - prompt > out:              # Gemini can count hidden thinking outside completion_tokens
        out = total - prompt
    reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    return hit, miss, out, reasoning


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute("""CREATE TABLE IF NOT EXISTS results(
                kind TEXT NOT NULL, key TEXT NOT NULL, text TEXT NOT NULL, meta TEXT,
                created REAL NOT NULL, hits INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(kind, key))""")
            self._db.execute("""CREATE TABLE IF NOT EXISTS spend(
                day TEXT NOT NULL, model TEXT NOT NULL, kind TEXT NOT NULL,
                requests INTEGER NOT NULL DEFAULT 0, hit INTEGER NOT NULL DEFAULT 0,
                miss INTEGER NOT NULL DEFAULT 0, output INTEGER NOT NULL DEFAULT 0,
                reasoning INTEGER NOT NULL DEFAULT 0, usd REAL NOT NULL DEFAULT 0,
                PRIMARY KEY(day, model, kind))""")

            self._db.execute("""CREATE TABLE IF NOT EXISTS web(
                source TEXT NOT NULL, key TEXT NOT NULL, data TEXT NOT NULL, fetched REAL NOT NULL,
                PRIMARY KEY(source, key))""")

    def get_web(self, source: str, key: str) -> tuple[dict, float] | None:
        """(answer, time) of a web dictionary; {} = it has no such word; None = never asked."""
        with self._lock:
            row = self._db.execute("SELECT data, fetched FROM web WHERE source=? AND key=?", (source, key)).fetchone()
        return (json.loads(row[0]), row[1]) if row else None

    def put_web(self, source: str, key: str, data: dict) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO web(source, key, data, fetched) VALUES(?,?,?,?)",
                             (source, key, json.dumps(data, ensure_ascii=False), time.time()))

    def web_counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._db.execute("SELECT source, COUNT(*) FROM web GROUP BY source"))

    def get(self, kind: str, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT text FROM results WHERE kind=? AND key=?", (kind, key)).fetchone()
            if row:
                self._db.execute("UPDATE results SET hits=hits+1 WHERE kind=? AND key=?", (kind, key))
        return row[0] if row else None

    def put(self, kind: str, key: str, text: str, meta: dict | None = None) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO results(kind, key, text, meta, created, hits) VALUES(?,?,?,?,?,0)",
                (kind, key, text, json.dumps(meta or {}, ensure_ascii=False), time.time()))

    def delete(self, kind: str, key: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM results WHERE kind=? AND key=?", (kind, key))

    def add_spend(self, model: str, kind: str, usage: dict, usd: float) -> None:
        hit, miss, out, reasoning = usage_counts(usage)
        row = (time.strftime("%Y-%m-%d"), model, kind, hit, miss, out, reasoning, usd)
        with self._lock:
            self._db.execute(
                """INSERT INTO spend(day, model, kind, requests, hit, miss, output, reasoning, usd)
                   VALUES(?,?,?,1,?,?,?,?,?)
                   ON CONFLICT(day, model, kind) DO UPDATE SET requests=requests+1, hit=hit+excluded.hit,
                   miss=miss+excluded.miss, output=output+excluded.output,
                   reasoning=reasoning+excluded.reasoning, usd=usd+excluded.usd""", row)

    def spend_summary(self) -> dict:
        """Online usage: today and all time, with per-model / per-task rows for today."""
        today = time.strftime("%Y-%m-%d")
        cols = "COUNT(*), COALESCE(SUM(requests),0), COALESCE(SUM(usd),0), COALESCE(SUM(hit),0), " \
               "COALESCE(SUM(miss),0), COALESCE(SUM(output),0)"
        with self._lock:
            t = self._db.execute(f"SELECT {cols} FROM spend WHERE day=?", (today,)).fetchone()
            a = self._db.execute(f"SELECT {cols} FROM spend").fetchone()
            rows = self._db.execute("SELECT model, kind, requests, usd FROM spend WHERE day=? ORDER BY usd DESC",
                                    (today,)).fetchall()
            models = self._db.execute("SELECT model, SUM(requests), SUM(usd) FROM spend GROUP BY model "
                                      "ORDER BY SUM(usd) DESC").fetchall()

        def pack(r):
            return {"requests": r[1], "usd": round(r[2], 5), "input_cached": r[3], "input_uncached": r[4],
                    "output": r[5]}
        return {"today": pack(t), "all_time": pack(a),
                "today_by_task": [{"model": m, "kind": k, "requests": n, "usd": round(u, 5)} for m, k, n, u in rows],
                "all_time_by_model": [{"model": m, "requests": n, "usd": round(u, 5)} for m, n, u in models]}

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {k: n for k, n in self._db.execute("SELECT kind, COUNT(*) FROM results GROUP BY kind")}

    def close(self) -> None:
        with self._lock:
            self._db.close()
