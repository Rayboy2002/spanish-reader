"""Tiny offline glossary of Mexicanisms (bridge/data/mx_slang.json, ~25 KB)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .spanish import STOPWORDS, contains_phrase, fold, fold_tokens

_PATH = Path(__file__).with_name("data") / "mx_slang.json"


@dataclass(frozen=True)
class SlangHit:
    key: str
    en: str
    note: str
    reg: str
    sure: bool = False                 # its context rule matched this sentence

    def prompt_line(self) -> str:
        reg = f" [{self.reg}]" if self.reg in ("vulgar", "derogatory", "rural") else ""
        note = f" ({self.note})" if self.note else ""
        return f"«{self.key}» = {self.en}{reg}{note}"


class Glossary:
    def __init__(self, path: Path = _PATH):
        data = json.loads(path.read_text(encoding="utf-8"))["entries"]
        self.by_key: dict[str, tuple[str, dict]] = {}
        self.phrases: list[tuple[list[str], str, dict]] = []
        for key, e in data.items():
            for form in [key, *e.get("alt", [])]:
                toks = fold_tokens(form)
                if not toks:
                    continue
                self.by_key.setdefault(" ".join(toks), (key, e))
                if len(toks) > 1:
                    self.phrases.append((toks, key, e))
        self.size = len(data)

    @staticmethod
    def _ctx_ok(e: dict, sentence: str) -> bool:
        pats = e.get("ctx")
        if not pats or not sentence:
            return True
        s = fold(sentence)
        return any(re.search(p, s) for p in pats)

    def match(self, term: str, sentence: str = "", lemmas: tuple[str, ...] = ()) -> list[SlangHit]:
        hits: dict[str, SlangHit] = {}

        def add(key: str, e: dict) -> None:
            if key not in hits and self._ctx_ok(e, sentence):
                hits[key] = SlangHit(key, e["en"], e.get("note", ""), e.get("reg", ""), bool(e.get("ctx") and sentence))

        term_toks = fold_tokens(term)
        for cand in [" ".join(term_toks), *(" ".join(fold_tokens(l)) for l in lemmas)]:
            if cand in self.by_key:
                add(*self.by_key[cand])
        # multi-word expressions in the sentence that include a clicked *content* word
        # (clicking "le" or "que" must not trigger "se le hace" / "me late que")
        sent_toks = fold_tokens(sentence)
        tset = {t for t in term_toks if t not in STOPWORDS}
        for toks, key, e in self.phrases:
            if tset & set(toks) and (contains_phrase(sent_toks, toks) or contains_phrase(term_toks, toks)):
                add(key, e)
        # single-word keys inside a selected phrase (e.g. "no seas tan fresa")
        if len(term_toks) > 1:
            for t in term_toks:
                if t in self.by_key and len(self.by_key[t][0].split()) == 1:
                    add(*self.by_key[t])
        return list(hits.values())[:3]


GLOSSARY = Glossary()
