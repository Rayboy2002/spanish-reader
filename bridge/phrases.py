"""Fixed expressions in the reader's sentence: «dedo del corazón» = middle finger.

Glossing a fixed expression word by word is confidently wrong ("the heart finger"), so every click first
asks which known expressions its words belong to in this sentence. Everything here is local:
  - Oxford compound headwords (dedo corazón), by exact lookups of the word groups around the click;
  - Oxford idioms filed under any content word nearby (echarle algo en cara a alguien);
  - Wiktionary's Spanish multiword entries (bridge/wiktionary.py);
  - ~180 Mexican idioms both of them lack (bridge/data/mx_idioms.json).

Matching is on dictionary forms: a verb matches in any tense and with any pronouns (nos echaba en cara ~
echarle algo en cara a alguien) and may be a few words away from the rest; nouns match in singular or plural;
possessives are interchangeable (en sus cinco sentidos ~ en mis cinco sentidos). A hit is evidence, not a verdict:
the prompt tells the model to ignore it when the sentence uses the words literally.
"""
from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import oxford
from .spanish import STOPWORDS, clitic_candidates, fold
from .wiktionary import WIKTIONARY

_WORD = re.compile(r"[^\W\d_]+")
_BREAK = re.compile(r"[.;:!?¿¡…()\"«»“”—\n]")
CLITICS = frozenset({"me", "te", "se", "nos", "os", "le", "les", "lo", "la", "los", "las"})
FUNCTION = STOPWORDS | CLITICS | {"mas", "cada", "todo", "toda", "todos", "todas", "ese", "esos", "esas", "como",
                                  "cuando", "donde", "porque", "aunque", "sobre", "hasta", "desde", "entre", "ante",
                                  "tras", "segun", "hacia", "ha", "he", "han", "ser", "estar", "haber"}
_POSS = frozenset({"mi", "mis", "tu", "tus", "su", "sus", "nuestro", "nuestra", "nuestros", "nuestras"})
_PREP = frozenset({"a", "de", "con", "por", "en", "para", "sobre", "ante", "del", "al"})
_ARTICLE = frozenset({"el", "la", "los", "las", "un", "una", "unos", "unas"})
_DETERMINER = _ARTICLE | _POSS | {"del", "al", "este", "ese", "aquel", "cada", "otro", "otra", "algun", "ningun"}
_PLACEHOLDER = frozenset({"algo", "alguien", "algn", "alguno"})
_INF = re.compile(r"^(?P<inf>.*?[aeií]r)(?P<cl>(?:me|te|se|nos|le|les|lo|la|los|las)*)$")
# an idiom listed with one of these often appears without it (lo dijo [estando] en sus cinco sentidos)
_LIGHT = frozenset({"ser", "estar", "andar"})
_ESTAR = frozenset({"estoy", "estás", "está", "estamos", "están", "esté", "estés", "estén", "estaba", "estabas", "estaban"})
_GO = frozenset({"vete", "véte", "vámonos", "vayámonos", "idos"})        # Oxford takes vete for vetar
_WITH_CLITICS = r"(?:me|te|se|nos|le|les|lo|la|los|las){1,2}"
MAX_GAP = 2                    # words allowed between the verb and the rest, pronouns not counted
# what may stand there; anything (but a verb) when the dictionary shows an object in that place (echarle ALGO en cara)
_ADVERBS = frozenset("""ya siempre nunca jamas muy mas menos mucho mucha muchos muchas poco poca bien mal tan tanto tanta casi
nada todo toda gran buen buena mal mala otra otro tambien tampoco solo aun todavia luego ahora un una unos unas""".split())
_ELSEWHERE = re.compile(r"Spain|Seville|Andalusia|Canar|Argentin|Uruguay|Paraguay|Chile|Peru|Bolivia|Ecuador|Colombia|"
                        r"Venezuela|Panama|Costa Rica|Cuba|Dominican|Puerto Ric|Caribbean|River Plate|Rioplatense|"
                        r"Southern Cone|South America|Andes|Philippin|Louisian")
_HERE = re.compile(r"Mexic|Latin America|Latam|Central America")
_OLD = re.compile(r"dated|archaic|obsolete")
# a stinging plant, "naked", "to leave in the lurch": in a novel nearly always just the words
_LITERAL = frozenset({"mala mujer", "al aire", "dejar tirado"})
_ALONE = frozenset({"a ver", "de nada"})             # only at the start of a clause: fui a ver a Lupita is not "let's see"
_PLACE = re.compile(r"\b(city|town|municipality|province|department|state|island|river|village|parish|county|capital|district)\b")


@dataclass(frozen=True)
class Slot:
    kind: str                  # "verb" | "word" | "func" | "poss"
    text: str                  # as written (accents matter for que/qué, se/sé, …)
    key: str                   # folded; infinitive for verbs
    object: bool = False       # verb: the dictionary form has an object right after it (echarle algo en cara)
    pronouns: int = 0          # verb: 1 = needs me/te/se (hacerse bolas is not hacer bolas), 2 = and to whom (írsele la mano)


@dataclass(frozen=True)
class PhraseHit:
    phrase: str                # dictionary form
    found: str                 # the words in the reader's sentence
    en: str
    source: str                # "Oxford" | "Wiktionary" | "Mexican usage" | "Americanismos" (definition in Spanish)
    labels: str
    start: int                 # token span in the sentence
    end: int
    lexical: int               # content words matched (ranking, and how sure the match is)
    literal_risk: bool = False # one content word plus an article or ser (de la tierra, ser lo último): often just literal
    example: bool = False      # the dictionary only shows it in an example ("… = he looked me up and down")
    uses: tuple[tuple[str, str], ...] = ()     # (context, translation) when it has several uses
    pronouns: int = 0          # Slot.pronouns of its verb: se dio cuenta is darse cuenta, not dar cuenta

    @property
    def id(self) -> str:
        return f"{self.source[:2]}:{fold(self.phrase)}"

    def prompt_line(self, use: int | None = None) -> str:
        lab = f" [{self.labels}]" if self.labels else ""
        if use is not None:
            ind, en = self.uses[use]
            return f"«{self.phrase}»{f' ({ind})' if ind else ''} = {en}{lab}"
        if self.example:
            return f"«{self.phrase}», as in: {self.en}{lab}"
        same = fold(self.found) == fold(self.phrase)
        return f"«{self.found}»{'' if same else f' (= {self.phrase})'} = {self.en}{lab}"


@dataclass(frozen=True)
class Token:
    raw: str
    low: str
    fold: str
    broken: bool               # punctuation that ends a phrase comes before this word


def tokenize(text: str) -> list[Token]:
    out, last = [], 0
    for m in _WORD.finditer(text or ""):
        out.append(Token(m[0], m[0].lower(), fold(m[0]), bool(out) and bool(_BREAK.search(text, last, m.start()))))
        last = m.end()
    return out


# --------------------------------------------------------------------------- dictionary forms

@functools.lru_cache(maxsize=16384)
def lemmas(low: str) -> frozenset[str]:
    """Folded dictionary forms of a word, from Oxford's own lemmatizer (echaba -> echar, dio -> dar)."""
    out = {fold(low)}
    if low in _ESTAR:                                  # está folds to esta (this)
        return frozenset({fold(low), "estar"})
    if fold(low) in FUNCTION:
        return frozenset(out)
    if low in _GO:
        out.add("ir")
    m = _INF.match(fold(low))
    if m and m["cl"] and _is_verb(m["inf"]):           # irse, hacerse, echarle
        out.add(m["inf"])
    heads = oxford.headwords(low)
    if fold(low) in {fold(h) for h in heads} and not _INF.match(fold(low)):
        # irregular forms and those with a pronoun are filed under themselves: íbamos, ponte, hágase, dio ▶ dar
        entries = oxford._spanish_entries(low)
        out |= {fold(e.headword) for e in entries} | {fold(e.xref[0]) for e in entries if e.xref}
        heads = heads if entries else ()               # only an English word: dale (valley)
    if not heads:                                      # dándoselo, or a plural Oxford misses (hijas)
        for c in [*clitic_candidates(low), *oxford.inflection_candidates(low)]:
            heads = oxford.headwords(c)
            if heads:
                break
    return frozenset(out | {fold(h) for h in heads})


@functools.lru_cache(maxsize=4096)
def _is_verb(inf: str) -> bool:
    return fold(inf) in {fold(h) for h in oxford.headwords(inf)}


@functools.lru_cache(maxsize=65536)
def pattern(phrase: str) -> tuple[Slot, ...]:
    """Dictionary form of an expression -> slots. Placeholders (algo, a alguien) are dropped."""
    text = re.sub(r"\([^)]*\)", " ", phrase)
    has_object = bool(re.match(r"\W*(?:no )?\w+ (?:a )?(?:algo|alguien)\b", text))
    words: list[str] = []
    for w in _WORD.findall(re.sub(r"\b(algo|alguien)/(?:a )?(algo|alguien)\b", r"\1", text)):
        low = w.lower()
        if fold(low) in _PLACEHOLDER:
            if words and fold(words[-1]) in _PREP:     # "… a alguien", "… de algo"
                words.pop()
            continue
        words.append(low)
    while len(words) > 2 and fold(words[-1]) in _PREP and _INF.match(fold(words[0])):
        words.pop()                                    # "dar con", but keep "a fuer de"
    slots: list[Slot] = []
    for i, w in enumerate(words):
        f = fold(w)
        m = _INF.match(f)
        first = i == 0 or (i == 1 and words[0] in ("no", "ni", "sin"))
        if first and m and (len(m["inf"]) > 2 or m["inf"] == "ir") and _is_verb(m["inf"]):
            slots.append(Slot("verb", w, m["inf"], has_object, m["cl"].startswith("se") + m["cl"].startswith("sele")))
        elif f in _POSS:
            slots.append(Slot("poss", w, f))
        elif f in FUNCTION:
            slots.append(Slot("func", w, f))
        else:
            slots.append(Slot("word", w, f))
    return tuple(slots)


@functools.lru_cache(maxsize=8192)
def _inflected_verb(low: str) -> bool:
    """echó, hacía… : a verb form that is not a dictionary word itself."""
    heads = {fold(h) for h in oxford.headwords(low)}
    return bool(_INF.match(fold(low))) or (bool(heads) and fold(low) not in heads
                                           and all(_INF.match(h) for h in heads))


def _lexical(slots) -> int:
    return sum(1 for s in slots if s.kind in ("verb", "word"))


def _usable(slots: tuple[Slot, ...], pos: str = "") -> bool:
    """Specific enough to search for: not "lo que", "ir a", "el caballo de"."""
    if len(slots) < 2 or not any(s.kind == "word" for s in slots):
        return False
    if len(slots) == 3 and slots[0].key == "ir" and slots[1].key == "a" and _INF.match(slots[2].key):
        return False                                   # voy a dar: the future of dar, not ir a dar a (to end up in)
    if _lexical(slots) >= 2:
        return True
    return pos in ("prep", "conj") or not (slots[-1].key in _PREP | _ARTICLE | {"que", "y"}
                                           or slots[0].key in _ARTICLE)


def _slot_ok(s: Slot, t: Token, inflect: bool = True, after_verb: bool = False) -> bool:
    if s.kind == "poss":                               # "su" stands for any possessive, "mi alma" does not
        return t.fold in _POSS if s.key in ("su", "sus") else t.fold == s.key
    if s.kind == "func":
        return t.low == s.text                         # accent-sensitive: que ≠ qué
    if s.kind == "verb":
        return s.key in lemmas(t.low)
    if t.fold == s.key:                                # junto ≠ juntó; a text without accents is fine
        return t.low == s.text or t.low == t.fold
    if after_verb and _INF.match(s.key) and t.fold.startswith(s.key) and re.fullmatch(_WITH_CLITICS, t.fold[len(s.key):]):
        return True                                    # voltear a ver: volteó a verme
    if not inflect:
        return False
    # singular / plural and gender, not the verb a noun comes from (vuelta ≁ volvió)
    if len(t.fold) < 4 or len(s.key) < 4 or t.fold[:3] != s.key[:3]:
        return False
    common = lemmas(t.low) & _noun_forms(s.text)
    return any(not _INF.match(c) for c in common)


@functools.lru_cache(maxsize=16384)
def _noun_forms(low: str) -> frozenset[str]:
    return frozenset(x for x in lemmas(low) if not _INF.match(x)) | {fold(low)}


def _pronouns(toks: list[Token], i: int) -> int:
    """How many of me / te / se / nos / le(s) go with the verb at i: attached, or up to 4 words before (se le va a ir);
    0 when only le(s) is there: "le daba color" is not darse color."""
    m = re.search(r"(?:r|ndo|[aeiounlz])((?:me|te|se|nos|les|le){1,2})(?:l[ao]s?)?$", toks[i].fold)
    found = re.findall(r"me|te|se|nos|les|le", m[1]) if m else []
    for j in range(i, max(0, i - 4), -1):
        if toks[j].broken:
            break
        found += [toks[j - 1].low] if toks[j - 1].low in ("me", "te", "se", "nos", "le", "les") else []
    return len(found) if set(found) - {"le", "les"} else 0


def match_at(slots: tuple[Slot, ...], toks: list[Token], i: int, inflect: bool = True) -> int:
    """Token index after the expression if it starts at token i, else -1. inflect: nouns may change number
    (dedos del corazón, dar gritos); fixed adverbs may not (a medias ≠ a media luz)."""
    if not _slot_ok(slots[0], toks[i], inflect) or _pronouns(toks, i) < slots[0].pronouns:
        return -1
    if slots[0].kind == "verb" and i and toks[i - 1].fold in _DETERMINER and not toks[i].broken \
            and fold(toks[i].low) in {fold(h) for h in oxford.headwords(toks[i].low)}:
        return -1                                      # el paso del tiempo: a noun here, not pasar
    j, k, gap, after_verb = i + 1, 1, 0, slots[0].kind == "verb"
    while k < len(slots):
        if j >= len(toks) or toks[j].broken:
            return -1
        if _slot_ok(slots[k], toks[j], inflect, slots[0].kind == "verb"):
            if slots[k].kind == "word" and slots[k - 1].kind == "verb" and toks[j - 1].fold in _DETERMINER:
                return -1                              # hacer [sus] piernas is not "hacer piernas"
            after_verb = after_verb and slots[k].kind == "func" and slots[k].key in CLITICS
            k, gap = k + 1, 0
        elif toks[j].fold in CLITICS and (after_verb or slots[k].kind == "verb"):
            pass                                       # pronouns move freely around the verb
        elif after_verb and gap < MAX_GAP and (toks[j].fold in _ADVERBS or
                                               slots[0].object and not _inflected_verb(toks[j].low)):
            gap += 1                                   # echaba [siempre] en cara
        else:
            return -1
        j += 1
    return j


def _variants(slots: tuple[Slot, ...]) -> list[tuple[Slot, ...]]:
    out = [slots]
    if slots and slots[0].kind == "verb" and slots[0].key in _LIGHT:
        rest = slots[1:]
        if len(rest) >= 3 and _lexical(rest) >= 2 and rest[0].key in _PREP:
            out.append(rest)                           # (estar) en sus cinco sentidos
    return out


# --------------------------------------------------------------------------- search

def _oxford_idioms(low: str):
    """(idiom, sense) pairs filed under a word in Oxford."""
    for e in oxford.word_entries(low):
        for s in e.senses:
            if s.kind == "idiom" and s.idiom:
                yield s.idiom, s
                for other in s.also:
                    if _HERE.search(other) or not _ELSEWHERE.search(other):      # pasársele la mano (Chile)
                        yield other, s


@functools.cache
def _mexican() -> dict[str, list[tuple[str, str, str, str]]]:
    """Curated Mexican idioms (phrase, English, labels, part of speech) by each of their content words."""
    out: dict[str, list] = {}
    for row in json.loads((Path(__file__).with_name("data") / "mx_idioms.json").read_text(encoding="utf-8"))["idioms"]:
        for key in {t.fold for t in tokenize(row[0])} - FUNCTION:
            out.setdefault(key, []).append(tuple(row))
    return out


def _uses(en: str) -> tuple[tuple[str, str], ...]:
    """"(of a person) to be hot; (of food) to taste good" -> one use each."""
    found = tuple(re.findall(r"\((of [^)]+|as [^)]+)\) ([^;]+)", en))
    return found if len(found) > 1 else ()


def _idiom_en(s: oxford.Sense) -> str:
    if s.trans:
        out = s.trans[0]
        for t in s.trans[1:6]:
            if len(out) + len(t) < 100:
                out += ", " + t
        return out
    return "; ".join(f"{a} = {b}" for a, b in s.examples[:1])


def _region(labels: list[str]) -> str:
    keep = [x for x in labels if not re.search(r"^\W*$", x)]
    return ", ".join(keep[:3])


def _found(toks: list[Token], a: int, b: int) -> str:
    return " ".join(t.raw for t in toks[a:b])


def _compounds(toks: list[Token], lo: int, hi: int):
    """Oxford headwords of several words: word groups that start and end on a content word."""
    for a in range(lo, hi):
        if toks[a].fold in FUNCTION:
            continue
        for b in range(min(hi, a + 5), a + 1, -1):
            if toks[b - 1].fold in FUNCTION or any(t.broken for t in toks[a + 1:b]):
                continue
            group = " ".join(t.low for t in toks[a:b])
            if not oxford.headwords(group):
                continue
            for e in oxford._spanish_entries(group):
                trans = [t for s in e.senses for t in s.trans]
                if " " in e.headword and trans:
                    labels = next((_region(s.labels) for s in e.senses if s.trans), "")
                    yield PhraseHit(e.headword, _found(toks, a, b), ", ".join(trans[:3]), "Oxford", labels, a, b, 2 + b - a)
                    break


def find(sentence: str, term: str = "", limit: int = 2) -> list[PhraseHit]:
    """Expressions in `sentence` that contain the clicked word / overlap the selected words; with no
    term, all expressions in the text (for translations). Best first."""
    toks = tokenize(sentence)
    span = _locate(toks, term) if term else (0, len(toks))
    if term and span is None:                          # typed in the term box, or a different sentence
        toks = tokenize(term)
        span = (0, len(toks))
    if not toks:
        return []
    a0, b0 = span
    single = bool(term) and b0 - a0 == 1
    if single and toks[a0].fold in FUNCTION:
        return []
    lo, hi = (max(0, a0 - 7), min(len(toks), b0 + 7)) if term else span
    hits: list[PhraseHit] = list(_compounds(toks, max(lo, a0 - 4), min(hi, b0 + 4)))

    seen: set[str] = set()
    for i in range(lo, hi):
        t = toks[i]
        if t.fold in FUNCTION or t.low in seen:
            continue
        seen.add(t.low)
        for idiom, s in _oxford_idioms(t.low):
            hits += _search(toks, lo, hi, idiom, "", _idiom_en(s), "Oxford", _region(s.labels), example=not s.trans,
                            uses=tuple((g.ind, g.text()) for g in s.groups) if len(s.groups) > 1 else ())
        for p in WIKTIONARY.phrases(lemmas(t.low)):
            if fold(p.phrase) not in _LITERAL:
                hits += _search(toks, lo, hi, p.phrase, p.pos, p.en, "Wiktionary", p.labels)
        for phrase, en, labels, pos in {x for k in lemmas(t.low) for x in _mexican().get(k, ())}:
            hits += _search(toks, lo, hi, phrase, pos, en, "Mexican usage", labels, uses=_uses(en))

    if term:
        hits = [h for h in hits if h.start < b0 and h.end > a0 and (not single or h.start <= a0 < h.end)]
        whole = " ".join(t.fold for t in toks[a0:b0])
        if single:
            hits = [h for h in hits if not h.literal_risk]
        else:                                          # a selection: expressions that account for most of it
            hits = [h for h in hits if _share(h, toks, a0, b0) >= 0.6
                    and (not h.literal_risk or fold(h.found) == whole)]
    else:
        hits = [h for h in hits if not h.literal_risk]
    return _best(hits, limit)


def _share(h: PhraseHit, toks: list[Token], a: int, b: int) -> float:
    """Share of the selected words that the expression explains (articles and pronouns not counted)."""
    inside = [i for i in range(a, b) if toks[i].fold not in _ARTICLE | CLITICS] or list(range(a, b))
    return sum(1 for i in inside if h.start <= i < h.end) / len(inside)


def _search(toks, lo, hi, phrase, pos, en, source, labels, example=False, uses=()):
    out = []
    if _ELSEWHERE.search(labels) and not _HERE.search(labels):
        return out                                     # another country's idiom
    for slots in _variants(pattern(phrase)):
        if not en or not _usable(slots, pos):
            continue
        weak = _lexical(slots) < 2
        plain = slots[0].key == "ser" and _lexical(slots) == 2      # fue lo último que oyó: usually just that
        if weak and (_OLD.search(labels) or pos == "n") or pos == "prop" and _PLACE.search(en) and "Mexic" not in en:
            continue
        inflect = pos == "n"
        for i in range(lo, hi):
            j = match_at(slots, toks, i, inflect)
            if j > 0 and not (i and not toks[i].broken and fold(phrase) in _ALONE):
                if pos == "prop" and not toks[i].raw[:1].isupper():
                    continue
                out.append(PhraseHit(phrase.strip(" ,"), _found(toks, i, j), en, source, labels, i, j, _lexical(slots),
                                     plain or weak and any(x.key in _ARTICLE for x in slots), example, uses,
                                     slots[0].pronouns))
        if out:
            break
    return out


def _best(hits: list[PhraseHit], limit: int) -> list[PhraseHit]:
    """Longest expressions first; one per place in the sentence; translations before examples, the Mexican list
    before Oxford before Wiktionary."""
    trust = {"Mexican usage": 0, "Oxford": 1}
    hits = sorted(hits, key=lambda h: (-(h.end - h.start), -h.lexical, -h.pronouns, "Spain" in h.labels, h.example,
                                       trust.get(h.source, 2), "Mexic" not in h.labels))
    out: list[PhraseHit] = []
    for h in hits:
        if any(h.start < o.end and h.end > o.start for o in out):
            continue                                   # inside or overlapping a longer one
        out.append(h)
        if len(out) >= limit:
            break
    return sorted(out, key=lambda h: h.start)


def _locate(toks: list[Token], term: str) -> tuple[int, int] | None:
    want = [t.fold for t in tokenize(term)]
    n = len(want)
    if not n:
        return None
    for i in range(len(toks) - n + 1):
        if [t.fold for t in toks[i:i + n]] == want:
            return i, i + n
    return None


def covers(hit: PhraseHit, sentence: str, term: str) -> bool:
    """Does the expression account for every content word the reader selected?"""
    want = [t.fold for t in tokenize(term) if t.fold not in FUNCTION]
    have = {t.fold for t in tokenize(hit.found)}
    return bool(want) and all(w in have for w in want)
