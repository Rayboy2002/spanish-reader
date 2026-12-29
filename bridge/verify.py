"""Does Gemma's gloss agree with the dictionaries? Plain word matching, no model.

The 4B model sometimes ignores correct evidence and translates by sound or word by word: jacales "jackals" right
above Oxford's only sense, "hut". check() compares line 1 with every English translation in the evidence:
  - agreement  -> the card shows where the meaning comes from ("✓ Oxford");
  - conflict   -> the model is asked once more, with the dictionary's own words in the question; if that still
                  conflicts and the dictionary is unambiguous, its translation is shown instead;
  - no evidence -> the card says so ("AI guess: no dictionary has this"), instead of sounding sure.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_STOP = frozenset("""a an the of to in on at by for with from as and or but be is are was were been being am it its he she him
her his they them their you your i me my we us our this that these those there here so very too much more most not no do does
did done one's one somebody someone something oneself himself herself themselves itself sb sth who whom which what when
where how if than then up down out off over into about just also only some any etc used refers person thing word
have has had having get got gets make makes made made""".split())
_IRREGULAR = {a: b for b, forms in {
    "throw": "threw thrown", "run": "ran", "feel": "felt", "go": "went gone", "say": "said", "tell": "told",
    "take": "took taken", "come": "came", "give": "gave given", "know": "knew known", "think": "thought",
    "bring": "brought", "leave": "left", "keep": "kept", "hold": "held", "stand": "stood", "sit": "sat", "fall": "fell fallen",
    "rise": "rose risen", "break": "broke broken", "speak": "spoke spoken", "write": "wrote written", "drive": "drove driven",
    "eat": "ate eaten", "drink": "drank drunk", "sleep": "slept", "wake": "woke woken", "hide": "hid hidden", "bite": "bit bitten",
    "wear": "wore worn", "tear": "tore torn", "shoot": "shot", "hang": "hung", "sing": "sang sung", "begin": "began begun",
    "see": "saw seen", "find": "found", "lose": "lost", "pay": "paid", "send": "sent", "spend": "spent", "teach": "taught",
    "catch": "caught", "buy": "bought", "fight": "fought", "seek": "sought", "grow": "grew grown", "blow": "blew blown",
    "fly": "flew flown", "draw": "drew drawn", "show": "shown", "swim": "swam swum", "steal": "stole stolen",
    "choose": "chose chosen", "freeze": "froze frozen", "ride": "rode ridden", "swear": "swore sworn", "lie": "lay lain",
    "lay": "laid", "mean": "meant", "meet": "met", "lead": "led", "light": "lit", "foot": "feet", "tooth": "teeth",
    "child": "children", "man": "men", "woman": "women", "mouse": "mice", "goose": "geese", "wife": "wives", "life": "lives",
    "knife": "knives", "leaf": "leaves", "thief": "thieves", "shelf": "shelves", "wolf": "wolves"}.items() for a in forms.split()}
_SUFFIX = re.compile(r"(?:iness|ness|ingly|edly|ings?|ied|ies|ed|es|ly|er|s|e|y)$")


def _stem(w: str) -> str:
    w = _IRREGULAR.get(w, w)
    s = _SUFFIX.sub("", w)
    s = s if len(s) >= 3 else w
    return s[:-1] if len(s) > 3 and s[-1] == s[-2] and s[-1] not in "ls" else s     # stopp(ed) -> stop


def words(text: str) -> set[str]:
    """Stems of the content words of an English gloss."""
    out = set()
    for w in re.findall(r"[a-zà-ÿ]+(?:'[a-z]+)?", (text or "").lower()):
        w = w.removesuffix("'s")
        if w not in _STOP and len(w) > 1:
            out.add(_stem(w))
    return out


def overlap(a: set[str], b: set[str]) -> bool:
    if a & b:
        return True
    return any(len(x) > 4 and len(y) > 4 and (x.startswith(y[:5]) or y.startswith(x[:5])) for x in a for y in b)


def mentions(text: str, meaning: str) -> bool:
    """Does a translation express this short meaning? "gave birth to" needs both words, "clear, explicit" either one."""
    got = words(text)
    for alt in re.split(r"\bor\b|[,;/]", re.sub(r"\([^)]*\)", "", meaning)):
        need = words(alt)
        # a bonfire may also be called a fire
        if need and sum(overlap({w}, got) or any(len(g) > 2 and w.endswith(g) for g in got) for w in need) >= 0.6 * len(need):
            return True
    return not words(meaning)


@dataclass
class Meaning:
    """One English meaning in the evidence."""
    source: str                        # shown on the card: "Oxford", "Wiktionary", "Mexican usage"
    en: str
    whole: bool = True                 # about the whole selection (not just one word of it)
    literal: frozenset[str] = frozenset()   # fixed expression: stems a word-by-word translation would also give
    example: bool = False              # only an example sentence: it can support an answer, not contradict one

    def agrees(self, got: set[str]) -> bool:
        if not self.literal:
            return overlap(got, words(self.en))
        for alt in re.split(r"[;,]", self.en):         # "the heart finger" shares "finger" with "middle finger":
            w = words(alt)                             # the words that make the difference must be there
            if w and (overlap(got, w - self.literal) or len(got & w) >= 0.66 * len(w)):
                return True
        return False


@dataclass
class Verdict:
    status: str                        # "ok" | "conflict" | "note" | "none"
    label: str = ""
    meanings: list[Meaning] = field(default_factory=list)

    def public(self) -> dict:
        return {"status": self.status, "label": self.label}


def line1(text: str) -> str:
    return next((ln.strip() for ln in (text or "").replace("**", "").splitlines() if ln.strip()), "")


def check(text: str, meanings: list[Meaning], spanish_source: str = "") -> Verdict:
    """spanish_source: evidence that only exists in Spanish (editor's note, americanisms), which word matching
    cannot judge; it is the source when no English meaning agrees."""
    got = words(line1(text))
    whole = [m for m in meanings if m.whole and words(m.en)]
    for m in whole:
        if m.agrees(got):
            return Verdict("ok", m.source, whole)
    whole = [m for m in whole if not m.example]
    if spanish_source:
        return Verdict("note", spanish_source, whole)
    if not whole:
        return Verdict("none", "", meanings)
    if not got:                                        # "it", "so", "with": nothing to compare
        return Verdict("ok", whole[0].source, whole)
    return Verdict("conflict", "", whole)
