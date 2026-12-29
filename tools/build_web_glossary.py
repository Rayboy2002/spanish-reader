#!/usr/bin/env python
"""Build data/web/wiktionary.sqlite, the local index bridge/wiktionary.py reads (needs internet once, ~1-3 min).

  .venv/bin/python tools/build_web_glossary.py            # download (21 MB, resumable), build (~10 MB), clean up
  .venv/bin/python tools/build_web_glossary.py --from DIR # use es-en.data and frequency.csv already in DIR

Source: github.com/doozan/spanish_data, refreshed regularly from English Wiktionary (CC BY-SA 4.0) and a
word-frequency list (hermitdave/FrequencyWords, CC BY-SA). Kept: every multiword entry; single-word senses only
where they add to Oxford (words Oxford lacks, senses labelled Mexico, Central America, rural, archaic…).
Nothing about you or your books is sent: it is a plain file download.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bridge import oxford, phrases  # noqa: E402
from bridge.spanish import fold  # noqa: E402

OUT = ROOT / "data" / "web" / "wiktionary.sqlite"
BASE = "https://raw.githubusercontent.com/doozan/spanish_data/master/"
FILES = {"es-en.data": 10_000_000, "frequency.csv": 1_000_000}      # name -> smallest plausible size
XREF = re.compile(r'^(?:[a-z ,-]*\b)?(?:synonym|alternative form|alternative spelling|alternative letter-case form|'
                  r'obsolete spelling|obsolete form|nonstandard form|rare form|misspelling|ellipsis|short for|clipping) '
                  r'(?:of )?"([^"]+)"')
FORM = re.compile(r'^(?:inflection|plural|feminine|masculine|female equivalent|gerund|past participle|superlative|'
                  r'augmentative|diminutive)\b[^"]*"')
USEFUL = re.compile(r"Mexic|Central America|rural|archaic|dated|obsolete|historical|New Mexico")
MAX_EN = 110


def download(name: str, dest: Path, min_size: int) -> None:
    """Resumable: a slow or dropped connection continues where it stopped."""
    for _ in range(20):
        have = dest.stat().st_size if dest.exists() else 0
        headers = {"User-Agent": "spanish-reader/1.0 (personal reading aid)", "Accept-Encoding": "identity"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with httpx.stream("GET", BASE + name, headers=headers, timeout=30, follow_redirects=True) as r:
                if r.status_code == 416:               # already complete
                    break
                r.raise_for_status()
                total = have + int(r.headers.get("content-length", 0))
                with dest.open("ab" if r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_bytes(1 << 18):
                        f.write(chunk)
                        print(f"\r  {name}: {f.tell() / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)
            print()
            break
        except (httpx.TransportError, httpx.TimeoutException) as e:
            print(f"\n  connection dropped ({type(e).__name__}), resuming…")
            time.sleep(2)
    if not dest.exists() or dest.stat().st_size < min_size:
        sys.exit(f"could not download {name}; try again later")


def parse(path: Path):
    """es-en.data -> (word, pos, [(gloss, labels)])."""
    word, pos, senses, new = None, "", [], False
    with path.open(encoding="utf-8") as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if ln == "_____" or ln.startswith("pos: "):
                if word is not None and senses:
                    yield word, pos, senses
                senses = []
                if ln == "_____":
                    word, new = None, True
                else:
                    pos = ln[5:]
            elif new:
                word, new, pos = ln, False, ""
            elif ln.startswith("  gloss: "):
                senses.append([ln[9:], ""])
            elif ln.startswith("    q: ") and senses:
                senses[-1][1] = ln[7:].strip(" ,")
    if word is not None and senses:
        yield word, pos, senses


def clean(gloss: str) -> str:
    g = re.sub(r"\s+", " ", gloss).strip()
    if g.startswith("Used other than") or "(please add" in g:
        return ""
    return g if len(g) <= MAX_EN else g[:MAX_EN].rsplit(" ", 1)[0] + "…"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from", dest="src", help="directory that already holds es-en.data and frequency.csv")
    args = ap.parse_args()
    if oxford._dict(oxford.OXFORD_ID) is None:
        sys.exit("the Oxford Spanish dictionary is not available in macOS Dictionary; open Dictionary.app settings first")
    with tempfile.TemporaryDirectory(prefix="wiktionary-") as tmp:
        src = Path(args.src or tmp)
        if not args.src:
            print("Downloading (github.com/doozan/spanish_data):")
            for name, size in FILES.items():
                download(name, src / name, size)
        build(src)


def build(src: Path) -> None:
    t0 = time.time()
    entries = list(parse(src / "es-en.data"))
    first: dict[str, str] = {}                         # word -> its first real gloss, to resolve "synonym of X"
    for w, _, senses in entries:
        for g, _q in senses:
            if w not in first and not XREF.match(g) and not FORM.match(g) and clean(g):
                first[w] = clean(g)

    def meaning(g: str) -> str:
        m = XREF.match(g)
        return first.get(m[1], "") if m else ("" if FORM.match(g) else clean(g))

    # every form -> frequency rank of the word it most often belongs to (madre -> 75, listed under padre)
    best: dict[str, tuple[int, int]] = {}
    with (src / "frequency.csv").open(encoding="utf-8") as f:
        next(f)
        for i, ln in enumerate(f, 1):
            _count, _lemma, _pos, _flags, usage = ln.rstrip("\n").split(",", 4)
            for part in usage.split("|"):
                n, _, form = part.partition(":")
                key = fold(form)
                if n.isdigit() and form and int(n) > best.get(key, (0, 0))[0]:
                    best[key] = (int(n), i)
    rank = {k: r for k, (_n, r) in best.items()}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript("""CREATE TABLE phrases(key TEXT, phrase TEXT, pos TEXT, en TEXT, labels TEXT);
                        CREATE TABLE words(key TEXT, word TEXT, pos TEXT, en TEXT, labels TEXT);
                        CREATE TABLE freq(key TEXT PRIMARY KEY, rank INTEGER) WITHOUT ROWID;
                        CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT);""")
    n_phrases = n_words = 0
    for w, pos, senses in entries:
        if " " in w:
            slots = phrases.pattern(w)
            if not phrases._usable(slots, pos):
                continue
            good = [(meaning(g), q) for g, q in senses]
            good = [(g, q) for g, q in good if g]
            if not good:
                continue
            good.sort(key=lambda x: "Mexic" not in x[1])                     # a Mexican sense first
            en = "; ".join(dict.fromkeys(g for g, _ in good[:2]))
            key = max((s for s in slots if s.kind in ("word", "verb")), key=lambda s: rank.get(s.key, 99_999))
            keys = {key.key} | (set() if key.kind == "verb" else phrases._noun_forms(key.text))
            for k in keys:
                db.execute("INSERT INTO phrases VALUES(?,?,?,?,?)", (k, w, pos, en, good[0][1]))
            n_phrases += 1
        elif len(w) > 2 and not w.startswith("-"):
            in_oxford = bool(oxford.headwords(w))
            for g, q in senses:
                en = meaning(g)
                if en and (not in_oxford or USEFUL.search(q)):
                    db.execute("INSERT INTO words VALUES(?,?,?,?,?)", (fold(w), w, pos, en, q))
                    n_words += 1
    db.executemany("INSERT INTO freq VALUES(?,?)", rank.items())
    info = {"source": "Wiktionary (CC BY-SA 4.0) via github.com/doozan/spanish_data", "built": time.strftime("%Y-%m-%d"),
            "phrases": n_phrases, "word_senses": n_words, "frequencies": len(rank)}
    db.executemany("INSERT INTO meta VALUES(?,?)", [(k, json.dumps(v)) for k, v in info.items()])
    db.executescript("CREATE INDEX ip ON phrases(key); CREATE INDEX iw ON words(key);")
    db.commit()
    db.execute("VACUUM")
    db.close()
    tmp.replace(OUT)
    print(f"{OUT.relative_to(ROOT)}: {n_phrases:,} expressions, {n_words:,} word senses, "
          f"{OUT.stat().st_size / 1e6:.1f} MB ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
