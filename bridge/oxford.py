"""Oxford Spanish->English lookups with Mexican-Spanish-aware fallbacks.

Resolution order for a clicked word:
  1. Oxford exact records, Spanish->English side only (entry ids "s_b-es-en…").
     The Oxford index lemmatizes many forms itself (comí -> comer, platícame -> platicar).
  2. lowercase / accent-stripped form
  3. enclitic stripping (dárselo -> dar, platicame -> platica -> platicar, vámonos -> vamos)
  4. accent restoration (platicame -> platícame)
  5. follow "▶ X" cross-references, including the exact target sense (vámonos ▶ ir)
  6. Larousse (Spanish-only) as a last resort (güey)
Multi-word selections: exact phrase headword, also without the words a reader happens to select
around it (el dedo del corazón -> dedo corazón), else idiom/example search inside the entries of the
phrase's content words (ni modo -> modo, qué padre -> padre). bridge/phrases.py finds expressions
around a single clicked word.
Sentence context marks idioms/short examples that occur in the sentence as "hits",
so the right sense (e.g. padre = "great" in ¡qué padre!) is prioritized.
"""
from __future__ import annotations

import copy
import functools
import html
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from urllib.parse import quote

from . import dcs
from .spanish import (PLACEHOLDERS, STOPWORDS, accent_variants, clean_term, clitic_candidates, derivation_candidates,
                      contains_phrase, content_words, fold, fold_tokens, inflection_candidates, strip_accents)

OXFORD_ID = "com.apple.dictionary.OxfordSpanish"
LAROUSSE_ID = "com.apple.dictionary.es.DGLEV"
D_NS = "http://www.apple.com/DTDs/DictionaryService-1.0.rng"
_D = "{%s}" % D_NS
ET.register_namespace("d", D_NS)

_MX = re.compile(r"\bMexic", re.I)
_LATAM = re.compile(r"Latin America", re.I)
_XREF = re.compile(r"x-dictionary:r:([^:#]+)(?::[^#]*)?(?:#xpointer\(//\*\[@id='([^']+)'\]\))?")
LONG_ENTRY_CHARS = 1800


@dataclass
class Group:
    """Translations that share a context: "(en respuesta a un pedido) of course, certainly"."""
    ind: str
    trans: list[str]
    gl: str                        # explanation: Creole (of European descent born in a Spanish American colony)

    def text(self) -> str:
        return ", ".join(self.trans[:4]) + (f" ({self.gl})" if self.gl else "")


@dataclass
class Sense:
    id: str
    kind: str                      # "sense" | "idiom"
    pos: str
    num: str = ""
    labels: list[str] = field(default_factory=list)
    ind: str = ""
    co: list[str] = field(default_factory=list)
    trans: list[str] = field(default_factory=list)
    examples: list[tuple[str, str]] = field(default_factory=list)
    idiom: str = ""
    also: list[str] = field(default_factory=list)     # other wordings: ¡faltaría más!, ¡no faltaba más!
    groups: list[Group] = field(default_factory=list)
    order: int = 0
    el: ET.Element | None = None

    @property
    def region(self) -> str:
        lab = " ".join(self.labels)
        return "mx" if _MX.search(lab) else ("latam" if _LATAM.search(lab) else "")


@dataclass
class Entry:
    id: str
    headword: str
    source: str                    # "oxford" | "larousse"
    root: ET.Element | None = None
    text: str = ""
    senses: list[Sense] = field(default_factory=list)
    xref: tuple[str, str, str] | None = None   # (title, entry_id, anchor_id)
    pos: list[str] = field(default_factory=list)
    frequent: bool = False
    anchors: dict[str, str] = field(default_factory=dict)   # any element id -> innermost sense id

    @property
    def is_xref_only(self) -> bool:
        return bool(self.xref) and not any(s.trans for s in self.senses)

    @property
    def is_verb(self) -> bool:
        return any(re.search(r"\bverb\b", p) for p in self.pos)     # not "adverb"


@dataclass
class Lookup:
    term: str
    sentence: str = ""
    resolved: str = ""
    method: str = "none"
    entries: list[Entry] = field(default_factory=list)
    phrase_hits: list[tuple[Entry, Sense]] = field(default_factory=list)
    hit_ids: set[str] = field(default_factory=set)
    surface_ids: set[str] = field(default_factory=set)   # senses whose examples use the clicked form
    matched_examples: dict[str, tuple[str, str]] = field(default_factory=dict)  # sense id -> example
    form_hint: str = ""                # derivation the resolver used (diminutive, -mente, rete-)
    ms: float = 0.0

    @property
    def found(self) -> bool:
        return bool(self.entries)

    @property
    def source(self) -> str:
        if not self.entries:
            return "none"
        return "oxford" if any(e.source == "oxford" for e in self.entries) else self.entries[0].source


# --------------------------------------------------------------------------- parsing

def _cls(el: ET.Element) -> list[str]:
    return el.get("class", "").split()


def _txt(el: ET.Element) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def _walk(el: ET.Element, stop: tuple[str, ...]):
    """Descendants in document order, not entering subtrees whose class is in `stop`."""
    for ch in el:
        c = _cls(ch)
        if any(s in c for s in stop):
            continue
        yield ch
        yield from _walk(ch, stop)


def _uniq(xs):
    seen, out = set(), []
    for x in xs:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _make_sense(el: ET.Element, kind: str, pos: str, order: int) -> Sense:
    s = Sense(id=el.get("id", ""), kind=kind, pos=pos, order=order, el=el)
    stack = list(reversed(list(el)))
    while stack:                      # manual walk so we can skip subtrees
        d = stack.pop()
        c = _cls(d)
        if "exg" in c or "semb" in c or "idmsec" in c:
            continue
        descend = False
        if "sn" in c and "ty_label" in c:
            s.num = s.num or _txt(d)
        elif "reg" in c or "lev" in c or "fld" in c or "gr" in c:
            s.labels.append(_txt(d).strip(",() "))
        elif "ind" in c:
            s.ind = s.ind or _txt(d).strip("() ")
        elif "co" in c:
            s.co.append(_txt(d).strip("‹›, "))
        elif "trans" in c:            # labels inside a translation (e.g. "lorry (British English)") stay there
            s.trans.append(_txt(d).strip(", "))
        elif "idm" in c:
            if s.idiom:
                s.also.append(_txt(d))
            s.idiom = s.idiom or _txt(d)
        else:
            descend = True
        if descend:
            stack.extend(reversed(list(d)))
    for d in _walk(el, ("semb", "idmsec")):
        if "exg" in _cls(d):
            ex = next((_txt(x) for x in d.iter() if "ex" in _cls(x)), "")
            tr = [_txt(x).strip(", ") for x in d.iter() if "trans" in _cls(x)]
            if ex:
                s.examples.append((ex, ", ".join(_uniq(tr))))
    s.labels = _uniq(s.labels)
    s.trans = _uniq(s.trans)
    for d in _walk(el, ("semb", "idmsec", "exg")):
        if "trg" in _cls(d):
            part = {k: [_txt(x) for x in _walk(d, ()) if k in _cls(x)] for k in ("ind", "trans", "gl")}
            trans = _uniq(_GENDER.sub("", t).strip(", ") for t in part["trans"])
            if trans:
                s.groups.append(Group("; ".join(_uniq(part["ind"])).strip("() "), trans,
                                      "; ".join(_uniq(part["gl"])).strip("() ")[:90]))
    return s


_GENDER = re.compile(r"\s*\((?:masculine and feminine|masculine|feminine|plural|\+ [^)]*)\)")


def explanation(s: Sense) -> str:
    """The whole text of a sense that has no translation: "(en México) = Partido Revolucionario Institucional"."""
    if s.el is not None and any("semb" in _cls(x) for x in s.el.iter() if x is not s.el):
        return ""                                      # only a heading over numbered sub-senses
    return re.sub(r"^\s*(?:[A-Z]\s+)?\d*\s*", "", _txt(s.el))[:160] if s.el is not None else ""


@functools.lru_cache(maxsize=2048)
def _parse(xml: str) -> Entry | None:
    i = xml.find("<html")
    try:
        root = ET.fromstring(xml[i:] if i >= 0 else xml)
    except ET.ParseError:
        return None
    ent = root if root.tag == f"{_D}entry" else root.find(f".//{_D}entry")
    if ent is None:
        return None
    e = Entry(id=ent.get("id", ""), headword=ent.get(f"{_D}title", ""), source="oxford", root=ent)
    hw = next((x for x in ent.iter() if "hw" in _cls(x)), None)
    e.frequent = hw is not None and hw.get("frequent") == "y"
    pos, order = "", 0
    for el in ent.iter():
        c = _cls(el)
        if "ps" in c:
            pos = _txt(el)
            e.pos.append(pos)
        elif "semb" in c or "idmsec" in c:
            e.senses.append(_make_sense(el, "idiom" if "idmsec" in c else "sense", pos, order))
            order += 1
    e.pos = _uniq(e.pos)
    e.text = _txt(ent)
    for s in e.senses:                 # document order: inner senses overwrite outer ones
        for x in s.el.iter():
            if x.get("id"):
                e.anchors[x.get("id")] = s.id
    if not any(s.trans for s in e.senses):
        a = next((x for x in ent.iter("a") if (x.get("href") or "").startswith("x-dictionary:")), None)
        if a is not None:
            m = _XREF.match(a.get("href", ""))
            if m:
                e.xref = (a.get("title") or _txt(a), m.group(1), m.group(2) or "")
    return e


# --------------------------------------------------------------------------- record access

def _dict(ident: str) -> dcs.Dictionary | None:
    return dcs.dictionaries().get(ident)


@functools.lru_cache(maxsize=4096)
def _spanish_entries(term: str) -> tuple[Entry, ...]:
    """Oxford Spanish->English entries for an exact term (Oxford lemmatizes inflections)."""
    d = _dict(OXFORD_ID)
    if d is None or not term:
        return ()
    out, seen = [], set()
    for _hw, xml in dcs.records(d, term, dcs.EXACT):
        if 'd:entry id="s_' not in xml[:1200]:
            continue          # English->Spanish side (e.g. "padre" = chaplain)
        e = _parse(xml)
        if e and e.id not in seen:
            seen.add(e.id)
            out.append(e)
    return tuple(out)


@functools.lru_cache(maxsize=16384)
def headwords(term: str) -> tuple[str, ...]:
    """Headwords Oxford files a form under (echaba -> echar); fast: entries are not read."""
    d = _dict(OXFORD_ID)
    return tuple(dict.fromkeys(dcs.headwords(d, term))) if d is not None else ()


def word_entries(word: str) -> list[Entry]:
    """Entries for a word as it stands in a text (inflected, with pronouns…)."""
    return _resolve_word(word)[0]


@functools.lru_cache(maxsize=1024)
def _larousse_entries(term: str) -> tuple[Entry, ...]:
    d = _dict(LAROUSSE_ID)
    if d is None or not term:
        return ()
    out = []
    for hw, text in dcs.records(d, term, dcs.EXACT, limit=4, version=dcs.TEXT):
        out.append(Entry(id=f"larousse:{hw}", headword=hw or term, source="larousse",
                         text=re.sub(r"\s+", " ", text).strip()))
    return tuple(out)


def _fallback_textdef(term: str) -> tuple[Entry, ...]:
    """Public-API fallback if the private record API is unavailable."""
    t = dcs.text_definition(term)
    return (Entry(id=f"text:{term}", headword=term, source="macos", text=t),) if t else ()


# --------------------------------------------------------------------------- resolution

def _resolve_word(w: str) -> tuple[list[Entry], str, set[str]]:
    """Returns (entries, method, anchor sense ids from cross-references)."""
    attempts: list[tuple[str, str]] = [(w, "exact")]
    if w != w.lower():
        attempts.append((w.lower(), "exact"))
    if strip_accents(w.lower()) != w.lower():
        attempts.append((strip_accents(w.lower()), "accent"))
    attempts += [(c, "inflection") for c in inflection_candidates(w)]      # hijas -> hija
    attempts += [(c, "clitic") for c in clitic_candidates(w)]
    for c, kind in derivation_candidates(w):           # muchachita, padrecito, retemuchas, -mente
        attempts.append((c, kind))
        if not any(ch in "áéíóú" for ch in c):         # detras -> detrás, cafe -> café
            attempts += [(v, kind) for v in accent_variants(c)]
    attempts += [(v, "accent") for v in accent_variants(w)]

    entries: list[Entry] = []
    method = "none"
    held: tuple[list[Entry], str] | None = None
    for cand, how in attempts:
        found = _spanish_entries(cand)
        if not found:
            continue
        if how == "diminutive" and not cand.endswith(("ando", "iendo", "yendo")):
            # diminutives are built on nouns, adjectives and adverbs (or gerunds: callandito); prefer
            # a frequent base (cabecita -> cabeza, not the rare noun "cabe"), else the first (pedazo)
            nominal = [e for e in found if not e.is_verb]
            if not nominal:
                continue
            if not any(e.frequent for e in nominal):
                held = held or (nominal, how)
                continue
            found = nominal
        entries, method = list(found), how
        break
    if not entries and held:
        entries, method = held
    if method == "exact" and w[-1:] == "s":           # gatas alone misses gato (cat; Mexico: maid), criadas finds only criar
        for one in inflection_candidates(w)[:1]:
            entries += [e for e in _spanish_entries(one) if e.id not in {x.id for x in entries} and not e.is_verb]

    anchors: set[str] = set()
    for e in list(entries):
        if e.xref:
            title, eid, anchor = e.xref
            targets = list(_spanish_entries(title))
            exact = [t for t in targets if t.id == eid]
            for t in exact or targets:
                if t.id not in {x.id for x in entries}:
                    entries.append(t)
                if anchor:
                    anchors.add(t.anchors.get(anchor, anchor))
            method = f"{method}+xref"
    return entries, method, anchors


_EDGE = STOPWORDS | {"ese", "esos", "esas", "estos", "estas", "aquel", "aquella", "todo", "toda", "cada", "otro", "otra"}


@functools.lru_cache(maxsize=2048)
def compound(phrase: str) -> tuple[Entry, ...]:
    """Entries of a compound headword inside a selection: "el dedo del corazón" -> dedo corazón.
    Also when typed without accents or with de for del ("dedo de corazon")."""
    words = re.findall(r"[^\W\d_]+", phrase.lower())
    while words and fold(words[0]) in _EDGE:
        words = words[1:]
    while words and fold(words[-1]) in _EDGE:
        words = words[:-1]
    if not 2 <= len(words) <= 6:
        return ()

    def spelled(w: str) -> str:                        # corazon -> corazón
        if w in _EDGE or any(c in "áéíóúü" for c in w):
            return w
        return next((h.lower() for h in headwords(w) if fold(h) == fold(w)), w)

    fixed = [spelled(w) for w in words]
    seen = []
    single = [next((h.lower() for h in headwords(w) if h[-2:] not in ("ar", "er", "ir")), w) if w not in _EDGE else w
              for w in fixed]
    for v in (words, fixed, single, ["del" if w == "de" else w for w in single],
              [w for w in single if w not in ("de", "del", "la", "el")]):
        group = " ".join(v)
        if len(v) < 2 or group in seen:
            continue
        seen.append(group)
        found = tuple(e for e in _spanish_entries(group) if " " in e.headword)
        if found:
            return found
    return ()


def _overlap(sentence_tokens: set[str], s: Sense) -> float:
    """How much of the sense's examples overlap the reader's sentence (0..1)."""
    best = 0.0
    for ex, _ in s.examples:
        et = set(fold_tokens(ex))
        if et:
            best = max(best, len(et & sentence_tokens) / len(et))
    return best


_CLITIC_TOKENS = frozenset({"me", "te", "se", "nos", "os", "le", "les", "lo", "la", "los", "las"})


def _cl(tokens: list[str]) -> list[str]:
    """Pronouns are interchangeable when matching phrases: se nos hace ~ se me hace."""
    return ["§" if t in _CLITIC_TOKENS else t for t in tokens]


def _stems(tokens) -> set[str]:
    return {t[:4] for t in tokens}


def _near(tokens: list[str], stems: set[str]) -> bool:
    """All stems occur within a short window (avoids '…tarda… en hacerse' matches)."""
    pos = [i for i, t in enumerate(tokens) if t[:4] in stems]
    if not pos or {tokens[i][:4] for i in pos} != stems:
        return False
    return max(pos) - min(pos) <= len(stems) + 2


def _phrase_hits(entries: list[Entry], phrase: str, sentence: str = "",
                 matched: dict | None = None) -> list[tuple[Entry, Sense, float]]:
    pt = _cl([t for t in fold_tokens(phrase) if t not in PLACEHOLDERS])
    content = [t for t in fold_tokens(phrase) if t not in STOPWORDS and t not in PLACEHOLDERS]
    cstems = _stems(content)
    st = set(fold_tokens(sentence))
    hits = []
    for e in entries:
        for s in e.senses:
            score, ex_hit = 0.0, None
            if s.kind == "idiom" and s.idiom:
                it = _cl([t for t in fold_tokens(s.idiom) if t not in PLACEHOLDERS])
                if contains_phrase(it, pt) or (len(it) >= 2 and contains_phrase(pt, it)):
                    score = 3.0
            if not score:
                ex_hit = next(((ex, tr) for ex, tr in s.examples if contains_phrase(_cl(fold_tokens(ex)), pt)), None)
                score = 2.0 if ex_hit else 0.0
            if not score and len(cstems) >= 2:
                # inflected variants: "se nos hace tarde" ~ "se te va a hacer tarde"
                ex_hit = next(((ex, tr) for ex, tr in s.examples
                               if len(fold_tokens(ex)) <= 14 and _near(fold_tokens(ex), cstems)), None)
                score = 1.5 if ex_hit else 0.0
            if score:
                hits.append((e, s, score + (_overlap(st, s) if st else 0.0)))
                if ex_hit and matched is not None:
                    matched[s.id] = ex_hit
    hits.sort(key=lambda h: (-h[2], h[1].order))
    return hits


def _order_entries(entries: list[Entry], hit_ids: set[str], prefer_verbs: bool, term: str = "") -> list[Entry]:
    """Entries matched in the sentence first, then common words, then the word's own entry before one it is
    only a form of (harto before hartar, apero before aperar)."""
    own = {fold(term), *map(fold, inflection_candidates(term))}

    def key(ie):
        i, e = ie
        has_hit = any(s.id in hit_ids for s in e.senses)
        return (not has_hit, not (prefer_verbs and e.is_verb), not e.frequent, fold(e.headword) not in own,
                not any(s.region == "mx" and s.trans for s in e.senses), i)
    return [e for _, e in sorted(enumerate(entries), key=key)]


def _sentence_hits(entries: list[Entry], sentence: str) -> set[str]:
    """Sense ids whose idiom (or a very short example) occurs in the sentence."""
    st = fold_tokens(sentence)
    ids: set[str] = set()
    if not st:
        return ids
    for e in entries:
        for s in e.senses:
            if s.kind == "idiom" and s.idiom:
                it = [t for t in fold_tokens(s.idiom) if t not in PLACEHOLDERS]
                if len(it) >= 2 and contains_phrase(st, it):
                    ids.add(s.id)
                    continue
            for ex, _ in s.examples:
                et = fold_tokens(ex)
                if (2 <= len(et) <= 4 and contains_phrase(st, et)) or _name_pattern_in(sentence, ex):
                    ids.add(s.id)
                    break
    return ids


_RAW = re.compile(r"[a-záéíóúñüA-ZÁÉÍÓÚÑÜ]+")


def _name_pattern_in(sentence: str, example: str) -> bool:
    """An example with a sample name ('ha llamado un tal Méndez') matches the sentence when the
    two words before the name and a name slot occur there ('un tal Pedro Páramo')."""
    ex = _RAW.findall(example)
    i = next((k for k, t in enumerate(ex) if k > 0 and t[0].isupper()), None)
    if i is None or i < 2:
        return False
    st = [(fold(t), t[0].isupper()) for t in _RAW.findall(sentence)]
    pat = [(fold(t), k == i) for k, t in enumerate(ex[i - 2: i + 1], start=i - 2)]
    for i in range(len(st) - len(pat) + 1):
        if all((st[i + k][1] if wild else st[i + k][0] == w) for k, (w, wild) in enumerate(pat)):
            return True
    return False


def lookup(term: str, sentence: str = "") -> Lookup:
    t0 = time.perf_counter()
    q = clean_term(term)
    lk = Lookup(term=q, sentence=sentence or "")
    if not q:
        return lk
    if not dcs.PRIVATE_API or _dict(OXFORD_ID) is None:
        lk.entries, lk.method, lk.resolved = list(_fallback_textdef(q)), "macos-text", q
        lk.ms = (time.perf_counter() - t0) * 1000
        return lk

    words = q.split()
    if len(words) == 1:
        entries, method, anchors = _resolve_word(q)
        lk.hit_ids |= anchors
        if not entries:
            for cand in [q, q.lower(), *clitic_candidates(q)]:
                lar = _larousse_entries(cand)
                if lar:
                    entries, method = list(lar), "larousse"
                    break
        # a cliticized / cross-referenced form inside an example pinpoints the sense
        # (¡vámonos! -> irse "let's go"); plain inflections (comí) are too noisy for this.
        fq = fold(q)
        marked = "xref" in method or method == "clitic" or bool(clitic_candidates(q))
        if entries and marked and fq not in {fold(e.headword) for e in entries if not e.is_xref_only}:
            for e in entries:
                for s in e.senses:
                    if any(fq in fold_tokens(ex) for ex, _ in s.examples):
                        lk.surface_ids.add(s.id)
    else:
        entries, method = list(_spanish_entries(q) or _spanish_entries(q.lower())), "exact"
        if not entries:
            entries, method = list(compound(q)), "compound"
        if not entries:
            pool: list[Entry] = []
            for w in content_words(q):
                es, _m, anchors = _resolve_word(w)
                lk.hit_ids |= anchors
                pool += [e for e in es if e.id not in {p.id for p in pool}]
            hits = _phrase_hits(pool, q, sentence, lk.matched_examples)
            lk.phrase_hits = [(e, s) for e, s, _ in hits[:3]]
            lk.hit_ids |= {s.id for _, s in lk.phrase_hits}
            entries, method = pool, ("idiom" if hits else "words")
            if not hits:
                for w in content_words(q):
                    lar = _larousse_entries(w)
                    snip = [x for x in lar if fold(q) in fold(x.text)]
                    if snip:
                        entries = entries + snip
                        method = "larousse-phrase"
                        break

    if sentence:
        lk.hit_ids |= _sentence_hits([e for e in entries if e.source == "oxford"], sentence)
    lk.entries = _order_entries(entries, lk.hit_ids | lk.surface_ids, prefer_verbs=method.startswith("clitic"),
                                term=q)
    lk.method = method
    lk.resolved = ", ".join(_uniq([e.headword for e in lk.entries])) if lk.entries else ""
    head = lk.entries[0].headword if lk.entries else ""
    if method.startswith("diminutive") and head:
        lk.form_hint = f"diminutive of {head} (-ito/-ita: small, dear, or just affectionate)"
    elif method.startswith("adverb") and head:
        lk.form_hint = f"adverb (-mente) from {head}"
    elif method.startswith("intensifier") and head:
        pre = next(p for p in ("requete", "rete", "re") if q.lower().startswith(p))
        lk.form_hint = f"{pre}- is a colloquial Mexican intensifier ('very, really') + {head}"
    lk.ms = (time.perf_counter() - t0) * 1000
    return lk


# --------------------------------------------------------------------------- LLM digest

def _sense_line(s: Sense, with_examples: bool = False) -> str:
    bits = []
    if s.num:
        bits.append(s.num.strip())
    if s.labels:
        bits.append("[" + ", ".join(s.labels) + "]")
    if s.ind:
        bits.append(f"({s.ind})")
    if s.co:
        bits.append("‹" + ", ".join(s.co) + "›")
    if s.kind == "idiom" and s.idiom:
        bits.append(f"«{s.idiom}»")
    if s.trans:
        bits.append(", ".join(s.trans))
    if (with_examples or not s.trans) and s.examples:
        bits.append("▸ " + "; ".join(f"{a} = {b}" for a, b in s.examples[:2]))
    return " ".join(bits)


def _score(s: Sense, hits: set[str], surface: frozenset[str] | set[str] = frozenset()) -> float:
    sc = 0.0
    if s.id in hits:
        sc += 20
    if s.id in surface:
        sc += 8
    if s.region == "mx":
        sc += 6
    elif s.region == "latam":
        sc += 3
    elif s.labels and re.search(r"Spain|Southern Cone|River Plate|Andes|Chile|Peru|Colombia|"
                                r"Venezuela|Caribbean|Cuba|Argentina|Uruguay|Bolivia|Ecuador",
                                " ".join(s.labels)):
        sc -= 4
    sc += max(0.0, 4 - s.order * 0.8)
    if not s.trans and not s.examples:
        sc -= 10
    if s.kind == "idiom" and s.id not in hits:
        sc -= 3
    return sc


def _entry_digest(e: Entry, hits: set[str], budget: int, surface: set[str] = frozenset(),
                  exclude: set[str] = frozenset()) -> str:
    if e.source != "oxford":
        label = "Larousse, Spanish-only" if e.source == "larousse" else "macOS dictionary"
        return f"{e.headword} [{label}]: {e.text[:budget]}"
    if e.xref and not any(s.trans for s in e.senses):
        return f"{e.headword}: see {e.xref[0]}"
    ranked = sorted((s for s in e.senses if s.id not in exclude), key=lambda s: -_score(s, hits, surface))
    chosen, used = [], len(e.headword) + 12
    for s in ranked:
        line = _sense_line(s, with_examples=s.id in hits or s.id in surface)
        if not line or _score(s, hits, surface) < -5:
            continue
        if used + len(line) > budget and chosen:
            continue
        chosen.append(s)
        used += len(line) + 3
    if not chosen:
        return ""
    # the 4B model tends to take the first sense it sees, so lead with what this reader most
    # likely needs: senses matched in the sentence, then Mexico, then Latin America, then dictionary order
    chosen.sort(key=lambda s: (s.id not in hits and s.id not in surface,
                               s.kind == "idiom",            # idioms not in the sentence go last
                               s.region != "mx", s.region not in ("mx", "latam"), s.order))
    pos = "/".join(e.pos[:2])
    body = " · ".join(_sense_line(s, with_examples=s.id in hits or s.id in surface) for s in chosen)
    return f"{e.headword} ({pos}): {body}" if pos else f"{e.headword}: {body}"


def digest(lk: Lookup, budget: int = 480) -> str:
    """Compact, Mexico-first summary of the relevant entries for the LLM prompt."""
    if not lk.entries:
        return ""
    lines = []
    used_ids: set[str] = set()
    for e, s in lk.phrase_hits[:2]:
        ex = lk.matched_examples.get(s.id) or (s.examples[0] if s.examples else None)
        head = _sense_line(s, with_examples=False) if s.trans else " ".join(
            x for x in (f"[{', '.join(s.labels)}]" if s.labels else "", f"«{s.idiom}»" if s.idiom else "") if x)
        line = f"{head} ▸ {ex[0]} = {ex[1]}" if ex else head   # one example keeps the prompt short
        lines.append(f"«{lk.term}» in entry {e.headword}: {line.strip()}"[:240])
        used_ids.add(s.id)
    remaining = max(160, budget - sum(len(x) for x in lines))
    ents = [e for e in lk.entries if not e.is_xref_only][:3] or lk.entries[:1]
    for i, e in enumerate(ents):
        share = int(remaining * (0.6 if i == 0 and len(ents) > 1 else 1.0 / max(1, len(ents))))
        line = _entry_digest(e, lk.hit_ids, max(140, share), lk.surface_ids, used_ids)
        if line:
            lines.append(line)
    return "\n".join(lines)[: budget + 200]


# --------------------------------------------------------------------------- HTML card

def _xref_href(title: str) -> str:
    return "/lookup?term=" + quote(title or "") + "&from=xref"


_HTML_CACHE: dict[str, str] = {}


def _render_entry(e: Entry) -> str:
    cached = _HTML_CACHE.get(e.id)
    if cached is not None:
        return cached
    root = copy.deepcopy(e.root)
    for el in root.iter():
        c = _cls(el)
        if "semb" in c or "idmsec" in c:
            labels = " ".join(_txt(x) for x in _walk(el, ("exg", "semb", "idmsec")) if "reg" in _cls(x))
            if _MX.search(labels):
                el.set("class", el.get("class", "") + " mx")
            elif _LATAM.search(labels):
                el.set("class", el.get("class", "") + " latam")
        if el.tag == "a" and (el.get("href") or "").startswith("x-dictionary:"):
            el.set("href", _xref_href(el.get("title") or _txt(el)))
    s = ET.tostring(root, encoding="unicode", method="html", short_empty_elements=False)
    s = re.sub(r"<d:entry\b", "<div", s).replace("</d:entry>", "</div>")
    s = re.sub(r'\sxmlns:d="[^"]*"', "", s)
    s = re.sub(r'\sd:[\w-]+="[^"]*"', "", s)
    s = re.sub(r"<d:(\w+)[^>]*>\s*</d:\1>", "", s)
    s = re.sub(r"</?d:\w+[^>]*>", "", s)
    s = re.sub(r"\s(?:soundFile|prlexid|dialect|role)=\"[^\"]*\"", "", s)
    if len(_HTML_CACHE) > 600:
        _HTML_CACHE.clear()
    _HTML_CACHE[e.id] = s
    return s


def _mark_hits(s: str, hits: set[str]) -> str:
    for h in hits:
        s = re.sub(rf'(id="{re.escape(h)}"[^>]*?class=")', r"\1hit ", s, count=1)
    return s


def _sense_html(e: Entry, s: Sense) -> str:
    full = _render_entry(e)
    m = re.search(rf'<span id="{re.escape(s.id)}"', full) if s.id else None
    if not m:
        return html.escape(_sense_line(s, with_examples=True))
    # extract the balanced <span>…</span> starting at m
    depth, i = 0, m.start()
    for t in re.finditer(r"<(/?)span\b[^>]*>", full[m.start():]):
        depth += -1 if t.group(1) else 1
        if depth == 0:
            return full[m.start(): m.start() + t.end()]
    return html.escape(_sense_line(s, with_examples=True))


def render_html(lk: Lookup) -> str:
    """Oxford entry HTML for the card: highlights first, long entries collapsed."""
    if not lk.entries:
        return ""
    parts = []
    hl = []
    for e, s in lk.phrase_hits:
        hl.append((e, s))
    for e in lk.entries:
        if e.source != "oxford":
            continue
        for s in e.senses:
            if s.id in lk.hit_ids and (e, s) not in hl:
                hl.append((e, s))
    if hl:
        items = "".join(
            f'<div class="hlitem"><span class="hlhw">{html.escape(e.headword)}</span> {_sense_html(e, s)}</div>'
            for e, s in hl[:4])
        parts.append(f'<div class="ox-hl"><div class="hltitle">Matches this sentence</div>{items}</div>')
    for e in lk.entries:
        if e.source == "larousse":
            parts.append(f'<div class="entry larousse"><div class="src">Larousse · Spanish–Spanish</div>'
                         f'<p>{html.escape(e.text[:3000])}</p></div>')
        elif e.source == "macos":
            parts.append(f'<div class="entry"><p>{html.escape(e.text[:3000])}</p></div>')
        else:
            body = _mark_hits(_render_entry(e), lk.hit_ids)
            if len(e.text) > LONG_ENTRY_CHARS and len(lk.entries) > 0:
                mx_senses = [s for s in e.senses if s.region == "mx" and s.id not in lk.hit_ids]
                if mx_senses:
                    items = "".join(f'<div class="hlitem">{_sense_html(e, s)}</div>' for s in mx_senses[:3])
                    parts.append(f'<div class="ox-mx"><div class="hltitle">Mexico senses · '
                                 f'{html.escape(e.headword)}</div>{items}</div>')
                parts.append(f'<details class="ox-long"><summary>{html.escape(e.headword)} — full Oxford entry '
                             f'({len(e.text):,} chars)</summary>{body}</details>')
            else:
                parts.append(body)
    return "\n".join(parts)


_CLITIC_MEANING = {"me": "me/myself", "te": "you/yourself", "nos": "us/ourselves", "lo": "it/him",
                   "la": "it/her", "los": "them", "las": "them", "le": "to him/her", "les": "to them",
                   "se": "himself/herself/themselves"}


def clitic_form(lk: Lookup) -> str:
    """Deterministic analysis of a verb with attached pronouns, for the prompt.

    dárselo -> "dar (infinitive) + se [= le, to him/her before lo] + lo [it/him]".
    Each split is validated against Oxford (the stripped stem must resolve to the same
    verb), so nouns like 'calle' or forms like 'háblale' are not over-split."""
    term = lk.term.lower()
    if len(term.split()) != 1 or lk.source != "oxford":
        return ""
    verbs = {fold(e.headword) for e in lk.entries if e.is_verb}
    verbs |= {fold(e.xref[0]) for e in lk.entries if e.xref}
    if not verbs or fold(term) in verbs:
        return ""

    def resolves(base: str) -> bool:
        for e in _spanish_entries(base):
            if fold(e.headword) in verbs or (e.xref and fold(e.xref[0]) in verbs):
                return True
        return False

    stem, found, best = term, [], None
    for _ in range(3):
        c = next((c for c in ("nos", "los", "las", "les", "me", "te", "se", "lo", "la", "le")
                  if stem.endswith(c) and len(stem) - len(c) >= 2), None)
        if not c:
            break
        stem, found = stem[: -len(c)], [c, *found]
        base = strip_accents(stem)
        for cand in ([base, base + "s"] if c == "nos" and base[-1:] in "aeiou" else [base]):
            if resolves(cand):
                best = (cand, list(found))
                break
    if not best:
        return ""
    base, clitics = best
    lemma = next((e.headword for e in lk.entries if e.is_verb and resolves(base)), "") or sorted(verbs)[0]
    if base.endswith(("ar", "er", "ir", "ír")):
        form = "infinitive"
    else:
        # A gerund or command plus pronouns is written with an accent once the stress moves back
        # (jalándome, platícame, dámelo; but dame, hazlo): without one it is not that split
        # (chafalote is not chafa + lo + te).
        syllables = len(re.findall(r"[aeiou]+", strip_accents(base)))
        if ((syllables >= 2 and clitics) or len(clitics) >= 2) and not re.search(r"[áéíóú]", term):
            return ""
        form = f"gerund {base}" if base.endswith(("ando", "iendo", "yendo")) else f"affirmative command {base}"
    parts = []
    for i, c in enumerate(clitics):
        if c == "se" and i + 1 < len(clitics) and clitics[i + 1] in ("lo", "la", "los", "las"):
            parts.append("se [= le, to him/her/them, before lo/la]")
        else:
            parts.append(f"{c} [{_CLITIC_MEANING.get(c, '')}]")
    return f"{lemma} ({form}) + " + " + ".join(parts)


def wants_note(lk: Lookup, has_slang: bool) -> bool:
    """Is a second gloss line likely to teach something? (else the model stops at line 1)

    Yes for slang, phrases, words without an Oxford entry, inflected/cliticized forms,
    and words whose main or matched sense is labeled Mexico. Plain words (ventana,
    cajón) get a one-line gloss: Gemma otherwise pads them with filler notes."""
    if has_slang or lk.source != "oxford":
        return True
    if lk.method == "compound":                        # dedo corazón = middle finger: nothing to add
        return any(s.region for e in lk.entries for s in e.senses)
    if len(lk.term.split()) > 1:
        # a plain idiom Oxford already translates (de todos modos = anyway) needs no note
        return not lk.phrase_hits or any(s.region for _, s in lk.phrase_hits)
    if fold(lk.term) not in {fold(e.headword) for e in lk.entries if not e.is_xref_only}:
        return True
    for e in lk.entries:
        senses = [s for s in e.senses if s.trans]
        if senses and senses[0].region == "mx":
            return True
        if any(s.region == "mx" and (s.id in lk.hit_ids or s.id in lk.surface_ids) for s in e.senses):
            return True
    return False


def warmup() -> float:
    t0 = time.perf_counter()
    dcs.dictionaries()
    lookup("platicar", "Vamos a platicar.")
    return (time.perf_counter() - t0) * 1000
