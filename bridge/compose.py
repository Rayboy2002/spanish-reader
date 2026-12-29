"""Writing help: turns the model's labelled lines (prompts.COMPOSE_SYSTEM) into what the /write page shows.

The model corrects and rephrases; everything that can be checked is computed here instead of trusted:
- the differences between the learner's sentence and the corrected one are a real word diff;
- an explanation is kept only if it is about a word that really changed (Gemma 4 E4B also "explains"
  words it left alone, or writes "puedes → puedes"), and a change it forgot to explain is still listed;
- accent pairs (tu/tú, esta/está, ...) get a fixed, correct explanation;
- who the sentence is for is read from the English meaning ("I want to ask my teacher"): without that TONE
  line Gemma suggests slang (si te late) to a teacher.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from .spanish import CLITICS, clean_term, fold

_LABEL = re.compile(r"^\W*(FIXED|FIX|NATURAL|OTHER|WHY)\b[^\w:]*:\s*(.*)$")
_TONE = re.compile(r"^\[([^\]]{1,40})\]\s*")
_ARROW = re.compile(r"\s*(?:→|->|=>)\s*")
_QUOTES = " \t\"“”«»"

# Words that differ only by the accent: meaning without / with it.
ACCENT_PAIRS = {
    "esta": ("this", "is (estar)"), "estas": ("these", "you are (estar)"), "este": ("this", "subjunctive of estar"),
    "tu": ("your", "you"), "el": ("the", "he / him"), "mi": ("my", "me (after a preposition)"),
    "si": ("if", "yes / oneself"), "se": ("a pronoun (se llama)", "I know / be!"),
    "te": ("you (object)", "tea"), "de": ("of / from", "give (dar)"), "mas": ("but (literary)", "more"),
    "aun": ("even", "still / yet"), "que": ("that / than", "what (question or exclamation)"),
    "como": ("like / as / I eat", "how"), "cuando": ("when (not a question)", "when? (direct or indirect question)"),
    "donde": ("where (not a question)", "where? (direct or indirect question)"),
    "quien": ("who (not a question)", "who? (direct or indirect question)"),
    "cual": ("which (el cual)", "which? / what?"), "cuanto": ("as much as", "how much?"),
    "cuantos": ("as many as", "how many?"), "porque": ("because", "the reason (el porqué)"),
}

_PERSON = (r"(teacher|professor|tutor|instructor|principal|boss|manager|supervisor|coworker|colleague|client|customer|"
           r"doctor|dentist|nurse|landlord|landlady|neighbou?r|waiter|waitress|server|cashier|clerk|receptionist|"
           r"driver|police officer|officer|stranger|interviewer|in-laws?|(?:mother|father)-in-law)")
# only when the person is spoken to: "I have a doctor's appointment" says nothing about the listener
_SPOKEN_TO = re.compile(r"\b(?:ask|tell|email|text|messag|writ|call|thank|invit|answer|apologi[sz]|say|talk|speak|"
                        r"remind|order)(?:e|ing)?\b(?: \w+){0,2}? (?:my|the|a|an|our|his|her) (?:\w+ ){0,2}?" + _PERSON,
                        re.I)
_SAYS_TU = re.compile(r"\b(tu|te|ti|contigo|eres|estas|vas|has|\w{2,}(?:es|ias|aras|eras|iras)|\w+aste|\w+iste)\b")
_SAYS_USTED = re.compile(r"\b(usted|ustedes|su|sus|le|puede|podria|quiere|tiene|esta|disculpe)\b")
_VOCATIVE = re.compile(r"\b(profesora?|profe|maestr[oa]|doctora?|jef[ea]|licenciad[oa]|señora?|señorita)\b\s*[,.:!]", re.I)


def tone_hint(draft: str, meaning: str, address: str = "") -> str:
    """TONE line for the prompt when the listener is someone to be polite with, "" otherwise."""
    m = _SPOKEN_TO.search(meaning) or _VOCATIVE.search(draft)
    if not m and address != "usted":
        return ""
    who = f"said to a {m.group(1).lower()}: " if m else ""
    s, tu, usted = fold(draft), "si te parece bien, ¿me podrías…?", "si le parece bien, ¿me podría…?"
    if address:
        ask = f"a request: {usted if address == 'usted' else tu}"
    elif _SAYS_TU.search(s) and not _SAYS_USTED.search(s):
        ask = f"NATURAL keeps the learner's tú, as in {tu}; OTHER is the [more formal, usted] version, as in {usted}"
    else:
        ask = f"a request: {usted}"
    return f"{who}polite, neutral and warm, no slang at all ({ask})"


@dataclass
class Change:
    frm: str                  # words of the draft ("" = something was added)
    to: str                   # words of the corrected sentence ("" = something was removed)

    @property
    def frm_set(self) -> set[str]:
        return set(cores(self.frm))

    @property
    def to_set(self) -> set[str]:
        return set(cores(self.to))


def cores(s: str) -> list[str]:
    """Words without edge punctuation and capitals; accents kept (they are what learners get wrong)."""
    return [c for c in (clean_term(t).lower() for t in s.split()) if c]


def diff(draft: str, fixed: str) -> tuple[list[dict], list[Change]]:
    """(parts to display, word changes). Part kinds: same, soft (only capitals / punctuation), del, add."""
    a, b = draft.split(), fixed.split()
    parts: list[dict] = []
    changes: list[Change] = []

    def put(kind: str, words: list[str]) -> None:
        text = " ".join(w for w in words if w)
        if not text:
            return
        if parts and parts[-1]["k"] == kind == "same":
            parts[-1]["t"] += " " + text
        else:
            parts.append({"k": kind, "t": text})

    def change(old: list[str], new: list[str]) -> None:
        old = [clean_term(w) for w in old]
        put("del", old)
        put("add", new)
        c = Change(" ".join(w for w in old if w), " ".join(w for w in map(clean_term, new) if w))
        if c.frm or c.to:
            changes.append(c)

    ka, kb = [clean_term(w).lower() for w in a], [clean_term(w).lower() for w in b]
    for op, i1, i2, j1, j2 in SequenceMatcher(None, ka, kb, autojunk=False).get_opcodes():
        if op == "equal":
            for x, y in zip(a[i1:i2], b[j1:j2]):
                put("same" if x == y else "soft", [y])
        else:
            # words that differ only by an accent are their own change (cuando / ¿cuándo), not part of a bigger one
            old, new = a[i1:i2], b[j1:j2]
            fa, fb = [fold(w) for w in ka[i1:i2]], [fold(w) for w in kb[j1:j2]]
            for sub, p1, p2, q1, q2 in SequenceMatcher(None, fa, fb, autojunk=False).get_opcodes():
                if sub != "insert" and p2 - p1 == q2 - q1:
                    for x, y in zip(old[p1:p2], new[q1:q2]):
                        change([x], [y])
                else:
                    change(old[p1:p2], new[q1:q2])
    return parts, changes


def accent_reason(c: Change) -> str:
    """Explanation when only the accent changed, "" otherwise."""
    frm, to = c.frm.lower(), c.to.lower()
    if not frm or frm == to or fold(frm) != fold(to):
        return ""
    pair = ACCENT_PAIRS.get(fold(to))
    if not pair:
        return "Same word, but the accent mark belongs in the spelling."
    plain, accented = pair
    return (f"{to} = {accented}; without the accent, {frm} = {plain}." if to != fold(to)
            else f"{to} = {plain}; with the accent, {frm} = {accented}.")


def _moved_pronouns(changes: list[Change], fixed: str) -> dict[int, tuple[int, dict]]:
    """puedes mandame -> me puedes mandar: the diff sees "+ me" and "mandame -> mandar", which only make
    sense together. {index of the verb change: (index of the pronoun change, the row to show)}"""
    out = {}
    for j, verb in enumerate(changes):
        frm, to = fold(verb.frm), fold(verb.to)
        for i, pron in enumerate(changes):
            p = pron.to.lower()
            if (not pron.frm and p in CLITICS and frm.endswith(p) and re.fullmatch(r"\w+[aei]r", to)
                    and " " not in frm):
                between = re.search(rf"\b{p} ((?:\S+ ){{1,3}}){re.escape(verb.to)}\b", " ".join(cores(fixed)))
                first = between.group(1) if between else "… "
                out[j] = (i, {"from": verb.frm, "to": f"{p} {first}{verb.to}",
                              "why": f"With two verbs, the pronoun goes in front of both ({p} {first}{verb.to}) or on "
                                     f"the end of the infinitive ({first}{verb.to}{p})."})
                break
    return out


def _option(s: str) -> dict | None:
    """'[tone] Spanish | English' -> {tone, es, en}"""
    tone = ""
    if m := _TONE.match(s):
        tone, s = m.group(1).strip(), s[m.end():]
    es, _, en = s.partition("|")
    es = es.strip(_QUOTES)
    return {"tone": tone, "es": es, "en": en.strip(_QUOTES)} if es else None


def parse(text: str, final: bool = True) -> dict:
    """Labelled lines -> fields. While the answer is streaming (final=False) the last line is incomplete."""
    lines = text.replace("**", "").split("\n")
    if not final:
        lines = lines[:-1]
    out: dict = {"fixed": "", "fixes": [], "natural": None, "other": None, "why": ""}
    for line in lines:
        m = _LABEL.match(line.strip())
        if not m or not m.group(2).strip():
            continue
        label, rest = m.group(1), m.group(2).strip()
        if label == "FIXED":
            out["fixed"] = out["fixed"] or rest.strip(_QUOTES)
        elif label == "FIX":
            pair, _, why = rest.partition("|")
            sides = _ARROW.split(pair, maxsplit=1)
            if len(sides) == 2:
                out["fixes"].append((sides[0].strip(_QUOTES), sides[1].strip(_QUOTES), why.strip()))
        elif label in ("NATURAL", "OTHER"):
            key = label.lower()
            out[key] = out[key] or _option(rest)
        else:
            out["why"] = rest
    return out


def _explain(draft: str, fixed: str, changes: list[Change], claimed: list[tuple[str, str, str]]) -> list[dict]:
    """One row per real change (or group of changes the model explained together), in sentence order."""
    rows: dict[int, dict] = {}
    left = dict(enumerate(changes))
    in_draft, in_fixed = set(cores(draft)), set(cores(fixed))
    for j, (i, row) in _moved_pronouns(changes, fixed).items():
        if i in left:
            rows[j] = row
            del left[i], left[j]
    for wrong, right, why in claimed:
        w, r = cores(wrong), cores(right)
        if not why or re.match(r"no (change|error|correction)", why, re.I):
            continue
        touched = [i for i, c in left.items() if c.frm_set & set(w) or c.to_set & set(r)]
        if not touched:
            continue                      # about a word that did not change, or already explained
        first = changes[touched[0]]
        label = {"from": first.frm, "to": first.to}
        if w and r and set(w) <= in_draft and set(r) <= in_fixed and (len(touched) > 1 or not (first.frm and first.to)):
            label = {"from": wrong, "to": right}      # "desde lunes → desde el lunes" says more than "+ el"
        else:
            touched = touched[:1]
        rows[touched[0]] = {**label, "why": (accent_reason(first) if len(touched) == 1 else "") or why}
        for i in touched:
            left.pop(i)
    for i, c in left.items():
        rows[i] = {"from": c.frm, "to": c.to, "why": accent_reason(c)}
    return [rows[i] for i in sorted(rows)]


def review(draft: str, text: str, final: bool = True) -> dict:
    """Everything the page shows, from the draft and the (possibly partial) model answer."""
    p = parse(text, final)
    fixed, natural, other = p["fixed"], p["natural"], p["other"]
    out = {"fixed": fixed, "diff": [], "fixes": [], "clean": False, "natural": natural, "other": None,
           "same": False, "why": p["why"], "raw": ""}
    if fixed:
        out["diff"], changes = diff(draft, fixed)
        out["fixes"] = _explain(draft, fixed, changes, p["fixes"])
        out["clean"] = not changes
    if natural:
        out["same"] = cores(natural["es"]) == cores(fixed)
    if other and cores(other["es"]) not in (cores(fixed), cores(natural["es"]) if natural else None):
        out["other"] = other
    if final and not (fixed or natural):
        out["raw"] = text.strip()         # the model ignored the format: show what it said
    return out
