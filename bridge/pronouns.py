"""Who are le, les, su and sus? Spanish does not mark their gender and the 4B model guesses ("I squeezed his hands"
for the mother's). When the sentence before names exactly one person, the pronoun almost always means that person:
say so in the translation prompt. Anything less clear is left alone."""
from __future__ import annotations

import re

from .spanish import fold
from .wiktionary import WIKTIONARY

_SHE = set("""madre mama mamacita hermana hija tia abuela nana mujer senora senorita muchacha nina esposa viuda sobrina vieja
viejita novia reina maestra criada sirvienta comadre madrina nuera suegra prima dona ella difunta muerta enferma patrona""".split())
_HE = set("""padre papa hermano hijo tio abuelo hombre senor muchacho nino esposo viudo sobrino viejo viejito novio rey maestro
criado sirviente compadre padrino yerno suegro primo don el difunto muerto enfermo patron cura sacerdote soldado general capitan
licenciado doctor profesor presidente""".split())
_WORD = re.compile(r"[^\W\d_]+")
_PRONOUN = re.compile(r"\b([Ll]e|[Ss]u|[Ss]us)\s+(\w+)", re.U)
_DOUBLED = re.compile(r"\b(?:al|a (?:la|el|mi|tu|su|un|una|don|do\u00f1a|[A-Z\u00c1\u00c9\u00cd\u00d3\u00da\u00d1]\w+))\b", re.U)     # Al se\u00f1or no le gust\u00f3: said right there


def _people(sentence: str) -> list[tuple[str, str]]:
    """[(words, "she" | "he")] for the people a sentence names, in order; one entry per person phrase."""
    toks = [(m[0], m.start()) for m in _WORD.finditer(sentence)]
    out, i = [], 0
    while i < len(toks):
        raw, _ = toks[i]
        f = fold(raw)
        g = "she" if f in _SHE else "he" if f in _HE and raw != "el" and raw != "El" else ""
        if raw in ("él", "Él"):
            g = "he"
        if not g and raw[:1].isupper() and i:          # Dolores, Miguel: given names know their gender
            en = " ".join(s.en for s in WIKTIONARY.word(raw))
            g = "she" if "female given name" in en else "he" if re.search(r"\bmale given name", en) else ""
        if not g:
            i += 1
            continue
        j = i + 1                                      # doña Eduviges Dyada, mi padre Pedro Páramo
        while j < len(toks) and toks[j][0][:1].isupper():
            j += 1
        k = i - 1 if i and fold(toks[i - 1][0]) in ("mi", "tu", "su", "la", "el", "una", "un") else i
        out.append((" ".join(t for t, _ in toks[k:j]), g))
        i = j
    return out


def notes(text: str, prev: str = "", limit: int = 4) -> list[str]:
    """["«le prometí»: le = Mi madre (her)", …] for the pronouns that are clear."""
    sents = [s for s in re.split(r"(?<=[.?!…])\s+", text) if s.strip()]
    before = _people(re.split(r"(?<=[.?!…])\s+", prev.strip())[-1]) if prev.strip() and not re.search(r"[—«»]", prev) else []
    who: tuple[str, str] | None = before[0] if len(before) == 1 else None
    out = []
    for s in sents:
        here = _people(s)
        m = _PRONOUN.search(s)
        named_before = bool(here and m and s.find(here[0][0]) < m.start())
        # not in dialogue, where le and su are often "you", nor with usted
        doubled = m and m[1].lower() == "le" and _DOUBLED.search(s[:1].lower() + s[1:])
        if m and who and not named_before and not doubled and not re.search(r"[—«»“”\"]|\busted", s, re.I):
            en = "her" if who[1] == "she" else "him/his"
            out.append(f"«{m[1].lower()} {m[2]}»: {m[1].lower()} = {who[0]} ({en})")
        names = [p for p in here if fold(p[0]) not in ("ella", "el")]
        if re.search(r"[—«»]", s):                     # a new speaker: start again
            who = None
            continue
        if len(names) == 1:
            who = names[0]
        elif len(names) > 1 or (here and who and here[0][1] != who[1]):
            who = None
    return out[:limit]
