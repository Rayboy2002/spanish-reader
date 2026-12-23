"""Rule-based hints for Mexican constructions the 4B model misreads even with dictionary
evidence. Like FORM, they are computed from the sentence, not guessed."""
from __future__ import annotations

import re

from .spanish import fold, fold_tokens

_TIME = r"(?:entonces|ahora|hoy|ayer|ma[nñ]ana|esa noche|ese dia|el dia|la noche|las? \w+|el \w+)"
_NEG = {"no", "nunca", "ni", "jamas", "tampoco", "nada", "nadie"}


def _hasta_affirmative(text: str) -> bool:
    """'hasta entonces lo supe' / 'abren hasta las diez': hasta + time + a verb with no negation."""
    for m in re.finditer(rf"\bhasta {_TIME}\b,?\s+([^,.;:?!]{{1,40}})", text):
        clause = fold_tokens(m.group(1))
        if clause and not (set(clause) & _NEG) and len(clause) <= 6:
            return True
    return False


def hints(term: str, sentence: str) -> list[str]:
    t, s = fold(term), fold(sentence)
    out = []
    if "hasta" in fold_tokens(t) and (_hasta_affirmative(t) or (len(t.split()) == 1 and _hasta_affirmative(s))):
        out.append("Mexican hasta: hasta + a time + an affirmative verb means 'not until … / only then' "
                   "(hasta mañana llega = he won't arrive until tomorrow).")
    if "siempre" in fold_tokens(t) and re.search(r"de (manera|modo) que siempre|siempre s[ií]\b|siempre no\b|¿\s*siempre", s):
        out.append("Mexican emphatic siempre here means 'after all' (¿siempre sí vas a venir? = are you coming after all?).")
    if re.search(r"\bno (dejes|deje|dejen|dejar) de \w*(ar|er|ir)\b", s) and set(fold_tokens(t)) & {"dejes", "deje", "dejen", "dejar"}:
        out.append("no dejes de + infinitive = 'be sure to …', not 'don't stop …'.")
    return out
