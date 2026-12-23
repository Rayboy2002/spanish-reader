"""Per-book editor's glossary (e.g. the Cátedra footnotes of Pedro Páramo).

Files: data/books/<slug>.notes.json, written by tools/import_scanned_epub.py from the
reader's own copy. The book is identified by the title LUTE sends (book=…), slugged:
"Pedro Páramo" -> "pedro_paramo".

A note matches a click when its lemma relates to the clicked word (stem match, also
against the Oxford headwords) or, for phrase notes, when the phrase occurs in the
sentence and shares a word with the selection. Notes for frequent words (freq > 5:
siempre, se los, cobija…) only apply at the spot the editor annotated, recognised by
the words around it ("window"); rare words get their note everywhere.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .spanish import fold, fold_tokens

_DIR = Path(__file__).resolve().parents[1] / "data" / "books"
FREQ_LIMIT = 5
WINDOW_MIN = 0.6


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", fold(title or "")).strip("_")


def stem(w: str) -> str:
    """Same rule as the importer: infinitives lose their ending, other words 2 letters."""
    m = re.match(r"(.{3,}?)(?:arse|erse|irse|ar|er|ir)$", w)
    if m and len(w) > 5:
        return m.group(1)
    return w[: max(4, len(w) - 2)] if len(w) > 4 else w


def related(a: str, b: str) -> bool:
    """Is folded word `a` an inflection of lemma `b` (or vice versa)?

    Plurals (trojes~troje, pelones~pelón), gender pairs (cuarraco~cuarraca), diminutives
    (güerito~güero) and verb forms of an infinitive lemma (tentaleando~tentalear,
    enchinó~enchinarse). Deliberately strict: petaca≁petate, pelo≁pelón, páramo≁paraíso."""
    if a == b:
        return True
    for x, y in ((a, b), (b, a)):
        if x in (y + "s", y + "es"):
            return True
        if len(x) == len(y) and len(x) > 3 and x[:-1] == y[:-1] and {x[-1], y[-1]} <= {"a", "o"}:
            return True
        base = y[:-1] if y[-1:] in "aoe" else y
        if len(base) >= 3 and re.fullmatch(re.escape(base) + r"(?:c|ec)?it[oa]s?", x):
            return True
    m = re.match(r"(.{4,}?)(?:arse|erse|irse|ar|er|ir)$", b)
    if m and a.startswith(m.group(1)) and len(a) - len(m.group(1)) <= 6:
        return True
    m = re.match(r"(.{4,}?)(?:arse|erse|irse|ar|er|ir)$", a)
    return bool(m and b.startswith(m.group(1)) and len(b) - len(m.group(1)) <= 6)


@dataclass(frozen=True)
class Note:
    id: str
    lemma: str
    definition: str
    etym: str
    tokens: tuple[str, ...]
    window: tuple[str, ...]
    freq: int


@dataclass(frozen=True)
class NoteHit:
    note: Note
    here: bool                     # the annotated occurrence itself

    def prompt_line(self) -> str:
        d = re.sub(r"\s+", " ", self.note.definition).strip()
        return f"«{self.note.lemma}»: {d[:240]}"


class BookNotes:
    def __init__(self, directory: Path = _DIR):
        self.books: dict[str, list[Note]] = {}
        for f in sorted(directory.glob("*.notes.json")) if directory.exists() else []:
            try:
                raw = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            notes = []
            for n in raw:
                toks = tuple(n.get("tokens") or fold_tokens(n.get("lemma", "")))
                if toks and n.get("definition"):
                    notes.append(Note(n.get("id", "_".join(toks)), n["lemma"], n["definition"], n.get("etym", ""),
                                      toks, tuple(n.get("window", [])), int(n.get("freq", 0))))
            self.books[f.name.removesuffix(".notes.json")] = notes

    def has(self, title: str) -> bool:
        return slug(title) in self.books

    @staticmethod
    def _at_spot(n: Note, toks: list[str]) -> bool:
        if not n.window:
            return False
        s = set(toks)
        return sum(1 for t in n.window if t in s) / len(n.window) >= WINDOW_MIN

    @staticmethod
    def _phrase_in(toks: list[str], phrase: tuple[str, ...]) -> bool:
        n = len(phrase)
        return any(all(related(toks[i + k], phrase[k]) for k in range(n)) for i in range(len(toks) - n + 1))

    def match(self, title: str, term: str, sentence: str = "", lemmas: tuple[str, ...] = (),
              limit: int = 2) -> list[NoteHit]:
        notes = self.books.get(slug(title))
        if not notes:
            return []
        tt = fold_tokens(term)
        tt_acc = re.findall(r"[a-záéíóúñü]+", (term or "").lower())
        st = fold_tokens(sentence) or tt
        heads = [fold(h) for h in lemmas]
        hits = []
        for n in notes:
            if len(n.tokens) == 1:
                lt, lacc = n.tokens[0], n.lemma.lower()
                # same letters, different accents = different words (saco ≠ sacó, esta ≠ está)
                ok = any(related(t, lt) and not (t == lt and a != lacc and len(lacc.split()) == 1)
                         for t, a in zip(tt, tt_acc)) \
                    or any(related(h, lt) for h in heads if " " not in h)
            else:
                content = {t for t in n.tokens if len(t) > 2}
                ok = bool(content & set(tt) or any(related(t, c) for t in tt for c in content)) \
                    and self._phrase_in(st, n.tokens)
            if not ok:
                continue
            here = self._at_spot(n, st)
            if here or n.freq <= FREQ_LIMIT:
                hits.append(NoteHit(n, here))
        hits.sort(key=lambda h: (not h.here, -len(h.note.tokens)))
        return hits[:limit]

    def for_passage(self, title: str, text: str, limit: int = 4) -> list[NoteHit]:
        """Notes for words in a passage (translation pane)."""
        notes = self.books.get(slug(title))
        if not notes:
            return []
        toks = fold_tokens(text)
        out = []
        for n in notes:
            present = self._phrase_in(toks, n.tokens)
            if present and (n.freq <= FREQ_LIMIT or self._at_spot(n, toks)):
                out.append(NoteHit(n, self._at_spot(n, toks)))
        out.sort(key=lambda h: (not h.here, -len(h.note.tokens)))
        return out[:limit]


BOOKS = BookNotes()
