"""Local index of Wiktionary's Spanish entries (data/web/wiktionary.sqlite, ~10 MB).

Built once from the internet by tools/build_web_glossary.py; read-only and offline afterwards.
  phrases  17 000 multiword entries (dedo del corazón, papel de China, en sus cinco sentidos)
  words    senses that add to Oxford: words Oxford lacks, and senses labelled Mexico / rural / archaic
  freq     frequency rank (1 = commonest word) of the forms of the 25 000 commonest words
Text: Wiktionary contributors, CC BY-SA 4.0. Without the file everything still works, on Oxford alone.
"""
from __future__ import annotations

import functools
import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

from .spanish import fold

PATH = Path(__file__).resolve().parents[1] / "data" / "web" / "wiktionary.sqlite"


@dataclass(frozen=True)
class Phrase:
    phrase: str
    pos: str
    en: str
    labels: str


@dataclass(frozen=True)
class WordSense:
    word: str
    pos: str
    en: str
    labels: str

    @property
    def mexico(self) -> bool:
        return "Mexic" in self.labels


class Wiktionary:
    def __init__(self, path: Path = PATH):
        self._lock = threading.Lock()
        self._db = None
        if path.exists():
            self._db = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True, check_same_thread=False)

    @property
    def available(self) -> bool:
        return self._db is not None

    def _rows(self, sql: str, args=()) -> list[tuple]:
        if self._db is None:
            return []
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def phrases(self, keys: frozenset[str]) -> list[Phrase]:
        """Multiword entries indexed under any of these folded lemmas."""
        out = []
        for k in keys:
            out += _phrases(self, k)
        return out

    def word(self, *lemmas: str) -> list[WordSense]:
        """Extra senses for a word (first lemma that has any)."""
        for w in lemmas:
            rows = self._rows("SELECT word, pos, en, labels FROM words WHERE key = ? ORDER BY rowid", (fold(w),))
            exact = [r for r in rows if r[0].lower() == w.lower()] or rows      # esta ≠ está
            if exact:
                return [WordSense(*r) for r in exact]
        return []

    def rank(self, form: str, *lemmas: str) -> int:
        """How common a word is: 1 = commonest, 99 999 = not in the list. The form itself decides
        (curado is an adjective of its own, rarer than curar); its lemmas only when it is not listed."""
        for group in ((form,), lemmas):
            ranks = [r[0] for w in group for r in self._rows("SELECT rank FROM freq WHERE key = ?", (fold(w),))]
            if ranks:
                return min(ranks)
        return 99_999

    def info(self) -> dict:
        meta = dict(self._rows("SELECT k, v FROM meta")) if self.available else {}
        return {k: json.loads(v) for k, v in meta.items()}


@functools.lru_cache(maxsize=8192)
def _phrases(w: Wiktionary, key: str) -> tuple[Phrase, ...]:
    return tuple(Phrase(*r) for r in w._rows("SELECT phrase, pos, en, labels FROM phrases WHERE key = ?", (key,)))


WIKTIONARY = Wiktionary()
