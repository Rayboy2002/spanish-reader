#!/usr/bin/env python
"""How well does the dictionary layer cover a LUTE book's vocabulary?

  .venv/bin/python tests/book_coverage.py "Pedro Páramo" [--top 60] [--json tests/coverage_pedro_paramo.json]

Reads the book's pages from LUTE's database (no copy of the text is made), runs every
distinct word through bridge.oxford's resolution chain and reports token/type coverage by
path (exact, clitic, accent, xref, Larousse) plus the most frequent words with no entry.
Capitalized words that never appear lowercase are counted as names.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bridge import oxford  # noqa: E402
from bridge.slang import GLOSSARY  # noqa: E402

WORD = re.compile(r"[a-záéíóúñüA-ZÁÉÍÓÚÑÜ]+")


def pick_book(con, title: str, book_id: int | None = None) -> int:
    """One LUTE book id: --book-id if given; else the only book with this title; else the one
    imported by tools/import_scanned_epub.py (BkSourceURI scan-import:…)."""
    if book_id:
        return book_id
    rows = con.execute("SELECT BkID, COALESCE(BkSourceURI, '') FROM books WHERE BkTitle = ?", (title,)).fetchall()
    if len(rows) == 1:
        return rows[0][0]
    tagged = [r[0] for r in rows if r[1].startswith(("scan-import:", "epub-import:"))]
    if len(tagged) == 1:
        return tagged[0]
    sys.exit(f"{len(rows)} LUTE books titled {title!r} (ids {[r[0] for r in rows]}); pass --book-id")


def book_text(title: str, book_id: int | None = None) -> str:
    db = Path.home() / "Library/Application Support/Lute3/lute.db"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    bid = pick_book(con, title, book_id)
    rows = con.execute("SELECT TxText FROM texts WHERE TxBkID = ? ORDER BY TxOrder", (bid,)).fetchall()
    con.close()
    if not rows:
        sys.exit(f"No LUTE book titled {title!r}")
    return "\n".join(r[0] for r in rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("title")
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--json")
    ap.add_argument("--book-id", type=int)
    args = ap.parse_args()

    text = book_text(args.title, args.book_id)
    tokens = WORD.findall(text)
    lower_seen = {t for t in tokens if t[0].islower()}
    counts = collections.Counter(t.lower() for t in tokens)
    names = {w for w in counts if w not in lower_seen and any(t.lower() == w and t[0].isupper() for t in tokens)}

    t0 = time.perf_counter()
    result: dict[str, str] = {}
    for w in counts:
        if w in names:
            result[w] = "name"
            continue
        entries, method, _ = oxford._resolve_word(w)
        if entries:
            result[w] = "oxford:" + method.split("+")[0] + ("+xref" if "xref" in method else "")
        elif oxford._larousse_entries(w):
            result[w] = "larousse"
        elif GLOSSARY.match(w):
            result[w] = "slang"
        else:
            result[w] = "missing"
    dt = time.perf_counter() - t0

    by_path_types = collections.Counter(result.values())
    by_path_tokens = collections.Counter()
    for w, n in counts.items():
        by_path_tokens[result[w]] += n
    total_t, total_w = sum(counts.values()), len(counts)
    content_tokens = total_t - by_path_tokens["name"]
    covered = content_tokens - by_path_tokens["missing"]
    print(f"{args.title}: {total_t} tokens, {total_w} distinct words, {len(names)} names "
          f"(lookups {dt:.1f}s, {dt / total_w * 1000:.1f} ms/word)")
    print(f"token coverage (excluding names): {covered / content_tokens:.1%}   "
          f"type coverage: {1 - by_path_types['missing'] / (total_w - len(names)):.1%}")
    for path, n in by_path_tokens.most_common():
        print(f"  {path:18} {n:6} tokens  {by_path_types[path]:5} types")
    missing = sorted(((counts[w], w) for w, r in result.items() if r == "missing"), reverse=True)
    print(f"\nmost frequent words with no entry (top {args.top}):")
    print("  " + ", ".join(f"{w} ({n})" for n, w in missing[: args.top]))
    if args.json:
        Path(args.json).write_text(json.dumps({
            "title": args.title, "tokens": total_t, "types": total_w, "names": sorted(names),
            "by_path_tokens": dict(by_path_tokens), "by_path_types": dict(by_path_types),
            "missing": [{"word": w, "count": n} for n, w in missing]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
