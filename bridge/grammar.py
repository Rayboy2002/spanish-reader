"""Rule-based hints for Mexican constructions the 4B model misreads even with dictionary
evidence. Like FORM, they are computed from the sentence, not guessed. Each rule also knows what a
right answer looks like, so bridge/verify.py can notice when the model ignored it."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .spanish import fold, fold_tokens

_TIME = r"(?:entonces|ahora|hoy|ayer|ma[nñ]ana|esa noche|ese dia|el dia|la noche|las? \w+|el \w+)"
_NEG = {"no", "nunca", "ni", "jamas", "tampoco", "nada", "nadie"}


@dataclass(frozen=True)
class Rule:
    hint: str
    meaning: str                       # in a few words, for the second attempt
    right: str                         # regex a correct first line matches

    def accepts(self, line: str) -> bool:
        return bool(re.search(self.right, line, re.I))


HASTA = Rule("Mexican hasta: hasta + a time + an affirmative verb means 'not until … / only then' "
             "(hasta mañana llega = he won't arrive until tomorrow).",
             "not until then / only then", r"\bonly\b|n[o']t\b.*\buntil\b|\bnot until\b|\bwasn't until\b|\buntil\b$")
SIEMPRE = Rule("Mexican emphatic siempre here means 'after all' (¿siempre sí vas a venir? = are you coming after all?).",
               "after all, in the end", r"after all|anyway|in the end|finally|really|definite")
DEJES = Rule("no dejes de + infinitive = 'be sure to …', not 'don't stop …'.",
             "be sure to, don't fail to", r"be sure|make sure|don't (?:fail|forget)|without fail|be certain|do not (?:fail|forget)")
LA_DE = Rule("la de + noun (la de gente que vino) is an exclamation of quantity: 'so many …, what a lot of …'.",
             "so many, what a lot of, how many", r"so many|so much|how (?:many|much)|a lot|lots|all the|number of")
PADRE = Rule("padre before a name is a priest's title: 'Father …', not somebody's father.",
             "Father (a priest's title)", r"priest|\bFather\b|\breverend\b")

SALIR_A = Rule("salir a + a relative means to take after that person (salió a su abuela = she takes after her grandmother).",
               "to take after, to look or be like", r"take[sn]? after|took after|taking after|\blike\b|resembl|inherit")
_KIN = r"(?:mama|papa|madre|padre|abuel[oa]s?|ti[oa]s?|herman[oa]s?|famili\w+|suegr[oa]|padrin\w+|madrina)"


def _hasta_affirmative(text: str) -> bool:
    """'hasta entonces lo supe' / 'abren hasta las diez': hasta + time + a verb with no negation."""
    for m in re.finditer(rf"\bhasta {_TIME}\b,?\s+([^,.;:?!]{{1,40}})", text):
        clause = fold_tokens(m.group(1))
        if clause and not (set(clause) & _NEG) and len(clause) <= 6:
            return True
    return False


def rules(term: str, sentence: str) -> list[Rule]:
    t, s = fold(term), fold(sentence)
    out = []
    if "hasta" in fold_tokens(t) and (_hasta_affirmative(t) or (len(t.split()) == 1 and _hasta_affirmative(s))):
        out.append(HASTA)
    if "siempre" in fold_tokens(t) and re.search(r"de (manera|modo) que siempre|siempre s[ií]\b|siempre no\b|¿\s*siempre", s):
        out.append(SIEMPRE)
    if re.search(r"\bno (dejes|deje|dejen|dejar) de \w*(ar|er|ir)\b", s) and set(fold_tokens(t)) & {"dejes", "deje", "dejen", "dejar"}:
        out.append(DEJES)
    if re.match(r"la de \w+", t) and re.search(r"(?:^|[¡!¿?.,;:—\-«»\"“”]\s*)la de \w+", s):
        out.append(LA_DE)
    if re.search(rf"\b(?:sal[ií]|sal(?:iste|io|imos|ieron|e|es|en|go|ia|ias|ian|ido|ida)) a (?:mi|tu|su|la|el) {_KIN}\b", s) \
            and re.search(r"\bsal", t):
        out.append(SALIR_A)
    if t in ("padre", "el padre") and re.search(r"\b[Pp]adre\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+", sentence or ""):
        out.append(PADRE)
    return out


def hints(term: str, sentence: str) -> list[str]:
    return [r.hint for r in rules(term, sentence)]


def expected(hint_lines) -> Rule | None:
    """The rule behind the first of these hint lines."""
    return next((r for h in hint_lines for r in (HASTA, SIEMPRE, DEJES, LA_DE, PADRE, SALIR_A) if r.hint == h), None)
