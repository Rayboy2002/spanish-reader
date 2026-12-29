"""Everything the reader's dictionaries know about a click, a passage or a page, gathered for the model.

For a click the result is a numbered list of meanings (Evidence.options): the editor's note, the fixed expression the
word belongs to here, Oxford's senses (Mexican ones first), the curated Mexican glossary, the americanisms dictionary
and Wiktionary. The model picks a number and words that meaning for the sentence; verdict() and recheck() compare its
wording with the meaning it picked. All of it is local except the americanisms and Wikipedia entries, which come from
bridge/web.py's cache or, when web dictionaries are on, from a short live lookup.
"""
from __future__ import annotations

import functools
import re
import time
from dataclasses import dataclass, field

from . import grammar, oxford, phrases, pronouns, verify, web
from .booknotes import BOOKS, NoteHit
from .slang import GLOSSARY, SlangHit
from .spanish import fold, inflection_candidates
from .wiktionary import WIKTIONARY, WordSense

MAX_OPTIONS = 10               # meanings listed for the model; prefill costs ~0.2 s per 100 tokens
RARE_RANK = 4000               # commoner words are not looked up online: Oxford covers them, and an unusual
                               # regional sense of "mano" or "padre" would mislead more often than help
HARD_RANK = 10_000             # translations: commoner words with several plain senses are left to the translator
_PARTICIPLE = re.compile(r"(?:ad|id)[oa]s?$")


@dataclass(frozen=True)
class Option:
    """One numbered meaning in the prompt. The model first names the number that fits the sentence and then writes
    the gloss: a 4B model chooses well from a list, but writing freely it follows the first sense or a sound-alike."""
    text: str
    en: str                    # for verify.py; "" when the source is in Spanish
    source: str
    literal: frozenset[str] = frozenset()
    example: bool = False
    sense_id: str = ""         # Oxford sense, highlighted on the card when it is the one chosen
    gloss: str = ""            # its plain translation, if it may stand in for the model's answer


_POS = (("adjective", "adj."), ("adverb", "adv."), ("noun", "noun"), ("verb", "verb"))


def _oxford_options(lk: oxford.Lookup, room: int) -> list[Option]:
    """The word's senses, Mexican ones first, else in dictionary order: the best `room` of them when there are more."""
    entries = [e for e in lk.entries if e.source == "oxford" and not e.is_xref_only][:4]
    rows = []
    for i, e in enumerate(entries):
        for s in e.senses:
            if s.kind != "sense" or not (s.trans or s.examples or oxford.explanation(s)):
                continue
            rows.append((oxford._score(s, lk.hit_ids, lk.surface_ids) - 2 * i, i, e, s))
    keep = sorted(rows, key=lambda r: -r[0])[:room]
    out = []
    # Mexican senses first: for equally likely readings the model leans to the top of the list, and so do these books
    for _, i, e, s in sorted((r for r in rows if r in keep), key=lambda r: r[3].region != "mx"):
        pos = next((b for a, b in _POS if s.pos.find(a) >= 0), "")
        own = fold(e.headword) in {fold(lk.term), *map(fold, inflection_candidates(lk.term))}
        head = "" if own and len(entries) == 1 else (f"{pos}: " if own else f"{e.headword} ({pos}): " if pos else f"{e.headword}: ")
        labels = f"[{', '.join(s.labels[:3])}] " if s.labels else ""
        hint = f"‹{', '.join(s.co)[:40]}› " if s.co else ""
        if s.groups:
            body = "; ".join((f"({g.ind}) " if g.ind else "") + g.text() for g in s.groups)[:150]
        elif s.examples:
            body = "as in " + "; ".join(f"{a} = {b}" for a, b in s.examples[:1])[:110]
        else:
            body = oxford.explanation(s)
        gloss = "; ".join(", ".join(g.trans) for g in s.groups)
        more = [g.gl for g in s.groups] + [b for _, b in s.examples[: 0 if len(s.trans) > 1 else 3]]
        foreign = bool(labels and phrases._ELSEWHERE.search(labels) and not phrases._HERE.search(labels))
        out.append(Option(f"{labels}{head}{hint}{body}", "; ".join(x for x in [gloss, *more] if x), "Oxford",
                          example=not s.groups, sense_id=s.id, gloss="" if foreign else gloss))
    return out


@dataclass
class Evidence:
    lk: oxford.Lookup
    digest: str                                                   # Oxford in brief, for selections nothing explains
    slang: list[SlangHit]
    notes: list[NoteHit]
    form: str
    name: bool
    hints: tuple = ()
    phrases: list[phrases.PhraseHit] = field(default_factory=list)
    words: list[WordSense] = field(default_factory=list)          # Wiktionary senses Oxford lacks
    regional: list[tuple[str, dict]] = field(default_factory=list)  # (headword, americanisms sense)
    wiki: str = ""
    core: oxford.Lookup | None = None      # a selection with one content word (te vaciaste, está más buena): that word

    @property
    def sig(self) -> str:
        """Part of the cache key: an answer depends on the evidence it was given."""
        ids = [h.note.id for h in self.notes] + [p.id for p in self.phrases]
        ids += [f"am:{w}" for w, _ in self.regional] + ([f"wp:{self.wiki[:24]}"] if self.wiki else [])
        return ",".join(ids)

    @property
    def covering(self) -> phrases.PhraseHit | None:
        """The expression that explains the whole selection, if there is one."""
        multi = len(self.lk.term.split()) > 1
        return next((p for p in self.phrases if multi and phrases.covers(p, self.lk.sentence, self.lk.term)), None)

    @property
    def in_compound(self) -> bool:
        """The clicked word is part of a compound noun that Oxford translates: dedo del corazón."""
        return len(self.lk.term.split()) == 1 and any(
            p.source in ("Oxford", "Mexican usage") and not p.example and " " in p.phrase and not p.uses
            and phrases.pattern(p.phrase)[0].kind == "word" for p in self.phrases)

    @functools.cached_property
    def options(self) -> list[Option]:
        """Every meaning the dictionaries offer, most specific first."""
        multi, cover, out = len(self.lk.term.split()) > 1, self.covering, []
        # se me hace tarde (it's getting late) is not "se me hace" (I think): only entries about all its words
        inside = {t.fold for t in phrases.tokenize(cover.found)} - phrases.FUNCTION if cover else set()
        slang = [s for s in self.slang if not cover or inside <= {t.fold for t in phrases.tokenize(s.key)}]
        wanted = {t.fold for t in phrases.tokenize(self.lk.term)} - phrases.FUNCTION
        # certain in this sentence, by its context rule or because it is the whole selection: before the general senses
        first = [s for s in slang if s.sure or multi and wanted and wanted <= {t.fold for t in phrases.tokenize(s.key)}]
        whole = multi and bool(first)
        parts = self._literal() if multi else frozenset()
        for h in self.notes:
            out.append(Option(f"[editor's note{' on this passage' if h.here else ''}] {h.prompt_line()}", "", "Editor's note"))
        if any(h.here or h.note.freq <= 1 for h in self.notes):
            return out                                 # the edition explains this very passage: nothing to choose
        for p in self.phrases:
            if p is cover or not multi:
                lit, spanish = parts if multi else frozenset(), p.source == "Americanismos"
                if p.uses:                             # one option per use: a reply to thanks, to a request, …
                    out += [Option(f"[fixed expression] {p.prompt_line(i)}", en, p.source, gloss=en)
                            for i, (_ind, en) in enumerate(p.uses[:4])]
                else:
                    out.append(Option(f"[fixed expression] {p.prompt_line()}", "" if spanish else p.en, p.source, lit,
                                      p.example, gloss="" if spanish or p.example else p.en))
        if self.in_compound:
            return out                                 # never literal
        usage = {s.key: Option(f"[Mexican usage{f', {s.reg}' if s.reg else ''}] {s.prompt_line()}", s.en, "Mexican usage",
                               gloss=s.en) for s in slang}
        out += [usage.pop(s.key) for s in first]
        if multi and self.lk.method == "compound" and not cover:
            for e in self.lk.entries[:1]:
                en = ", ".join(t for s in e.senses for t in s.trans)
                out.append(Option(f"[fixed expression] «{e.headword}» = {en}", en, "Oxford", parts, gloss=en))
        elif multi:
            for e, s in self.lk.phrase_hits[:3] if not cover or cover.example else []:
                ex = self.lk.matched_examples.get(s.id) or (s.examples[0] if s.examples else None)
                text = ", ".join(s.trans[:3]) if s.kind == "idiom" and s.trans else ""
                text = (f"«{s.idiom}» = {text}" if text else f"as in {ex[0]} = {ex[1]}" if ex else "")[:150]
                if text:
                    out.append(Option(text, "; ".join([*(s.trans if s.kind == "idiom" else []), ex[1] if ex else ""]), "Oxford",
                                      example=True))
            if self.lk.method == "exact" or self.core and not cover and not whole:
                out += _oxford_options(self.lk if self.lk.method == "exact" else self.core, 6)
        else:
            others = len(out) + len(self.words) + len(self.regional) + len(usage)
            out += _oxford_options(self.lk, max(4, MAX_OPTIONS - others))
            out += [Option(f"[Larousse, in Spanish] {e.text[:220]}", "", "Larousse") for e in self.lk.entries[:1]
                    if e.source == "larousse"]
        out += usage.values()
        out += [Option(f"{'' if fold(w) == fold(self.lk.term) else w + ': '}{web.sense_line(s)}", "", "Americanismos")
                for w, s in self.regional if not multi or self.core and not cover and not whole]
        out += [Option(f"{f'[{w.labels[:40]}] ' if w.labels else ''}{'' if fold(w.word) == fold(self.lk.term) else w.word + ': '}"
                       f"{w.en}", w.en, "Wiktionary") for w in self.words]
        return out[:MAX_OPTIONS]

    def _literal(self) -> frozenset[str]:
        """Stems of a word-by-word translation of the selection."""
        out: set[str] = set()
        for t in phrases.tokenize(self.lk.term):
            if t.fold not in phrases.FUNCTION:
                for e in oxford.word_entries(t.low):
                    out |= verify.words("; ".join(x for s in e.senses for x in s.trans))
        return frozenset(out)

    def prompt_kw(self) -> dict:
        multi = len(self.lk.term.split()) > 1
        by_word = multi and not self.covering and not self.core and self.lk.method in ("words", "idiom")
        # of one word only, so not a numbered meaning of the whole selection: chaqueta in haciéndote la chaqueta
        also = "".join(f" | {w}: {web.sense_line(s)}" for w, s in self.regional) if by_word else ""
        return {"options": [o.text for o in self.options], "form": self.form, "name": self.name, "wiki": self.wiki,
                "hints": list(self.hints), "words": self.digest + also if by_word else "",
                # nothing explains it: the neighbouring sentences may
                "unsure": not self.covering and not self.notes and self.lk.method in ("words", "idiom", "none")}

    @property
    def rich(self) -> bool:
        """Something worth a second line in the gloss."""
        return bool(self.slang or self.notes or self.phrases or self.regional or self.words or self.wiki)

    @property
    def wants_note(self) -> bool:
        """A second line only where it can teach something; a 4B model pads the rest with filler or inventions."""
        if self.name and not self.notes:               # a name: who or what it is stands in line 1
            return False
        if (self.lk.method == "compound" or self.in_compound) and not self.slang and not self.notes:
            return False                               # dedo corazón = middle finger: nothing to add
        return oxford.wants_note(self.lk, self.rich)

    def sense_id(self, chosen: int | None) -> str:
        """The Oxford sense behind a chosen number, to highlight it on the card."""
        return self.options[chosen - 1].sense_id if chosen and chosen <= len(self.options) else ""

    def is_usual(self, chosen: int | None) -> bool:
        """The meaning chosen is the word's first one in Oxford: what a translator assumes anyway."""
        first = next((s.id for e in self.lk.entries if e.source == "oxford" and not e.is_xref_only
                      for s in e.senses if s.kind == "sense" and s.groups), "")
        return bool(first) and self.sense_id(chosen) == first

    # ---- for bridge/verify.py

    def verdict(self, text: str, chosen: int | None = None) -> verify.Verdict:
        """Do the dictionaries back this answer? chosen: the number the model named (None: any of them will do)."""
        rule = grammar.expected(self.hints)            # a grammar rule overrides the word's usual sense
        if rule:
            if rule.accepts(verify.line1(text)):
                return verify.Verdict("ok", "Mexican usage")
            return verify.Verdict("conflict", "", [verify.Meaning("Mexican usage", rule.meaning)])
        opts = self.options
        if chosen is not None and 1 <= chosen <= len(opts):
            opts = [opts[chosen - 1]]
        spanish = next((o.source for o in opts if not o.en), "") or ("Wikipedia" if self.wiki else "")
        v = verify.check(text, [verify.Meaning(o.source, o.en, True, o.literal, o.example) for o in opts if o.en], spanish)
        if self.name and v.status in ("none", "conflict"):
            return verify.Verdict("name", "")
        if v.status == "none" and chosen and len(opts) == 1:     # it rests on an example sentence of the dictionary
            return verify.Verdict("note", opts[0].source)
        return v


# ----------------------------------------------------------------------------- one click

def is_name(term: str, sentence: str) -> bool:
    """Capitalized and not sentence-initial ('… está la Media Luna') -> probably a name."""
    words = [w for w in term.split() if len(w) > 2]
    if not words or not all(w[:1].isupper() for w in words):
        return False
    i = sentence.find(term)
    return i > 0 and bool(re.search(r"[a-záéíóúñü,]\s*$", sentence[:i]))


def web_words(low: str) -> list[str]:
    """Headwords to ask the americanisms dictionary for, best first: arrimados -> arrimado, arrimar."""
    heads = [h.lower() for h in oxford.headwords(low)]
    nominal = [h for h in heads if not re.search(r"[aeií]r(se)?$", h)]
    verbs = [h for h in heads if h not in nominal]
    if nominal and fold(nominal[0]) == fold(low) and not verbs:       # irregular forms: dio ▶ dar
        verbs = [e.xref[0] for e in oxford._spanish_entries(low) if e.xref and e.xref[0].endswith("r")]
        nominal = [] if verbs else nominal
    singular = [c for c in inflection_candidates(low) if c not in nominal]
    if nominal:                                        # gata -> gato, -a; but not ceja -> cejo
        pair = [e.headword for e in oxford.word_entries(low) if e.headword != nominal[0] and not e.is_verb
                and fold(e.headword) == fold(nominal[0])[:-1] + "o"]
        out = nominal[:1] + pair[:1] + verbs[:1]
    elif verbs and _PARTICIPLE.search(low):
        out = [re.sub(r"[oa]s?$", "o", low)] + verbs[:1]
    elif verbs:
        out = verbs[:1]
    else:
        out = [low, *singular[:1]] if not low.endswith("s") else [*singular[:1], low]
    return list(dict.fromkeys(out))


def is_rare(low: str) -> bool:
    """Rare enough to look up online. Without the index there are no word frequencies: then only what Oxford lacks."""
    if not WIKTIONARY.available:
        return not oxford.word_entries(low)
    return WIKTIONARY.rank(low, *phrases.lemmas(low)) > RARE_RANK


def web_targets(term: str) -> list[str]:
    """Headwords worth asking the americanisms dictionary about for this click: a rare word itself; for a selection its
    content words, rarest first, because entries list the set phrases of their word (huevo: a huevo)."""
    words = [t.low for t in phrases.tokenize(term) if t.fold not in phrases.FUNCTION and len(t.low) > 2]
    if len(term.split()) == 1:
        return web_words(words[0])[:2] if words and is_rare(words[0]) else []
    words.sort(key=lambda low: -WIKTIONARY.rank(low, *phrases.lemmas(low)))
    return list(dict.fromkeys(x for low in words[:2] for x in web_words(low)[:1]))


def _regional(term: str, sentence: str, w: web.Web | None, known: bool) -> tuple[list, list]:
    """(senses, expressions) from cached americanisms entries of the clicked words."""
    if w is None:
        return [], []
    senses, exprs = [], []
    toks, multi = phrases.tokenize(sentence), len(term.split()) > 1
    span = phrases._locate(toks, term) or (0, len(toks))
    for word in web_targets(term):
        data = w.cached("asale", word)
        if not data:
            continue
        for p in web.regional_phrases(data):
            exprs += phrases._search(toks, 0, len(toks), p["phrase"], "phrase", web.sense_line(p), "Americanismos", "")
        if not senses:
            senses = [(word, s) for s in web.regional_senses(data, known)][:2 if not multi else 1]
    exprs = [h for h in exprs if h.start < span[1] and h.end > span[0]
             and (not multi or phrases._share(h, toks, *span) >= 0.6)]
    return senses, exprs[:1]


def gather(term: str, sentence: str, book: str = "", w: web.Web | None = None) -> Evidence:
    """All local evidence plus what the web cache already holds. Never touches the network."""
    lk = oxford.lookup(term, sentence)
    heads = tuple(e.headword for e in lk.entries)
    single = len(lk.term.split()) == 1
    content = [t.raw for t in phrases.tokenize(lk.term) if t.fold not in phrases.FUNCTION]
    core = oxford.lookup(content[0], sentence) if not single and len(content) == 1 and lk.method in ("words", "idiom") else None
    found = phrases.find(sentence, term) if term else []
    regional, extra = _regional(term, sentence, w, known=lk.source == "oxford")
    found += [h for h in extra if not any(h.start < p.end and h.end > p.start for p in found)]
    words: list[WordSense] = []
    if single:
        senses = WIKTIONARY.word(lk.term, *heads[:2])
        words = senses[:2] if lk.source != "oxford" else [s for s in senses if s.mexico][:2]
    name = is_name(term, sentence)
    wiki = web.name_line(w.cached("wikipedia", lk.term), lk.term) if w and name and _public_name(lk.term, book) else ""
    notes = BOOKS.match(book, term, sentence, heads) if book else []
    return Evidence(lk, oxford.digest(lk), GLOSSARY.match(term, sentence, heads), notes,
                    form=oxford.clitic_form(lk) or lk.form_hint, name=name, hints=tuple(grammar.hints(term, sentence)),
                    phrases=found, words=words, regional=regional, wiki=wiki,
                    core=core if core and core.source == "oxford" else None)


def _to_ask(ev: Evidence, book: str, w: web.Web) -> tuple[str, str] | None:
    """(source, word) that the web could still add to this evidence."""
    if not w.enabled() or ev.notes:                    # the book's own note already explains it
        return None
    term = ev.lk.term
    if ev.name:
        return ("wikipedia", term) if _public_name(term, book) and w.cached("wikipedia", term) is None else None
    if len(term.split()) > 1 and (ev.covering or ev.lk.method in ("exact", "compound") or len(term.split()) > 7):
        return None
    word = next((x for x in web_targets(term) if w.cached("asale", x) is None), None) if not ev.regional else None
    return ("asale", word) if word else None


async def gather_web(term: str, sentence: str, book: str, w: web.Web) -> tuple[Evidence, bool]:
    """gather(), after giving the web dictionaries a moment to answer for a word not looked up before.
    Returns (evidence, whether something new arrived)."""
    ev = gather(term, sentence, book, w)
    ask = _to_ask(ev, book, w)
    if not ask or not await w.get(*ask):
        return ev, False
    return gather(term, sentence, book, w), True


async def later(ev: Evidence, term: str, sentence: str, book: str, w: web.Web, wait_s: float = 12.0) -> Evidence | None:
    """Better evidence that arrives after the first answer was shown (the site asks for 5 s between requests, so a
    click can come too early); None when there is nothing to wait for or nothing new."""
    ask = _to_ask(ev, book, w)
    if not ask or not await w.wait(*ask, wait_s):
        return None
    newer = gather(term, sentence, book, w)
    return newer if newer.sig != ev.sig else None


_CHOICE = re.compile(r"^\s*(?:#\s*(\d{1,2})\s*[.:=)\-–]?|(\d{1,2})\s*[.:)])\s*")


def split_choice(text: str) -> tuple[int | None, str]:
    """"#6 organ-pipe cacti" -> (6, "organ-pipe cacti"); "10 pesos" -> (None, "10 pesos")."""
    m = _CHOICE.match(text or "")
    return (int(m[1] or m[2]), text[m.end():]) if m else (None, text or "")


async def without_choice(gen):
    """A gloss stream without its leading "#6 ": yields ("choice", number) once it is known, then the text."""
    head, open_ = "", True
    try:
        async for kind, data in gen:
            if kind == "reset":
                head, open_ = "", True
            elif kind == "token" and open_:
                head += data
                if re.match(r"^\s*(?:#?\s*\d{0,2}\s*[.:=)\-–]?\s*)$", head):
                    continue                           # still inside the number
                n, rest = split_choice(head)
                open_ = False
                if n is not None:
                    yield "choice", n
                data = rest
            elif kind == "done" and open_ and head.strip():
                yield "token", split_choice(head)[1]
            yield kind, data
    finally:
        await gen.aclose()


def recheck(ev: Evidence, messages: list[dict]):
    """check() for the LLM layer: None when the gloss agrees with the meaning it chose, else how to ask again."""
    from .llm import Retry
    rule = grammar.expected(ev.hints)

    def check(raw: str) -> Retry | None:
        n, text = split_choice(raw)
        v = ev.verdict(text, n)
        only = ev.options[0] if len(ev.options) == 1 and ev.options[0].gloss else None
        if v.status != "conflict" or n == 0 and not (only or rule):   # #0 = "none of these fits": its reading stands
            return None
        options = list(dict.fromkeys(re.sub(r"\s*\([^)]*\)", "", m.en)[:90] for m in v.meanings))
        extra = (f"\nCHECK: a first answer was «{verify.line1(text)[:60]}», but the meaning chosen for «{ev.lk.term}» is: "
                 f"{' | '.join(options[:4])}. Answer again: that meaning worded to fit the SENTENCE, or another number."
                 if n else f"\nCHECK: a first answer was «{verify.line1(text)[:60]}», but «{ev.lk.term}» here means: "
                           f"{' | '.join(options[:4])}. Answer again with that meaning, worded to fit the SENTENCE.")
        again = [messages[0], {"role": "user", "content": messages[1]["content"] + extra}]

        def accept(second_raw: str) -> str:
            n2, second = split_choice(second_raw)
            if ev.verdict(second, n2 if n2 else None).status != "conflict" or not only and not rule:
                return second_raw
            if only and ev.covering and only.gloss.startswith("to "):  # a verb phrase may be meant literally
                return second_raw
            words = re.sub(r"\s*\([^)]*\)", "", rule.meaning if rule else only.gloss)
            return "#1 " + ", ".join(re.split(r"[,;]\s*", words)[:2])      # one meaning, no doubt: the dictionary's words
        return Retry(again, accept)
    return check


# ----------------------------------------------------------------------------- a passage (translations)

@dataclass
class PassageEvidence:
    notes: list[NoteHit]
    phrases: list[phrases.PhraseHit]
    words: list[tuple[str, str]]
    pronouns: list[str] = field(default_factory=list)
    hard: list[tuple[str, str, str, str]] = field(default_factory=list)      # see hard_words(); settled before translating

    @property
    def sig(self) -> str:
        return ",".join([h.note.id for h in self.notes] + [p.id for p in self.phrases] + [f"w:{w}" for w, _ in self.words]
                        + self.pronouns + [f"h:{x[0]}" for x in self.hard])

    def prompt_kw(self) -> dict:
        return {"notes": [h.prompt_line() for h in self.notes], "expressions": [p.prompt_line() for p in self.phrases],
                "words": [f"{w}: {m}" for w, m in self.words], "pronouns": self.pronouns}


def passage(text: str, book: str = "", w: web.Web | None = None, prev: str = "", limit: int = 5) -> PassageEvidence:
    """Expressions and rare Mexican words of a passage, so the translator does not take them word by word."""
    notes = BOOKS.for_passage(book, text) if book else []
    found = [h for h in phrases.find(text, limit=40) if (h.lexical >= 2 or len(h.found.split()) >= 4)
             and not (h.found.istitle() and not h.phrase.istitle())]          # la Media Luna: a name here
    found = sorted(found, key=lambda h: -h.lexical)[:limit]
    toks = phrases.tokenize(text)
    taken = {i for h in found for i in range(h.start, h.end)}
    noted = {t for h in notes for t in h.note.tokens}
    words = _confirmed(text, noted, found)
    settled = {t.fold for key, _ in words for t in phrases.tokenize(key)}
    for i, t in enumerate(toks):
        if i in taken or t.fold in phrases.FUNCTION | settled or len(t.low) < 4 or t.fold in noted or t.raw[0].isupper():
            continue
        if any(t.low == x for x, _ in words) or not is_rare(t.low):
            continue
        m = _short_meaning(t.low, w)
        if m:
            words.append((t.low, m))
    words = words[:limit]
    return PassageEvidence(notes, sorted(found, key=lambda h: h.start), words, pronouns.notes(text, prev),
                           hard_words(text, prev, notes, found, words, w))


def _confirmed(text: str, skip: set[str], found, limit: int = 3) -> list[tuple[str, str]]:
    """Entries of our Mexican glossary that a context rule or the whole phrase confirms: la ceja del cerro, ¡aguas!, ni modo."""
    out: dict[str, str] = {}
    for sentence in re.split(r"(?<=[.?!…])\s+", text):
        for t in phrases.tokenize(sentence):
            if t.fold not in phrases.FUNCTION and t.fold not in skip:
                for h in GLOSSARY.match(t.raw, sentence):
                    if (h.sure or " " in h.key) and not any(fold(h.key) in fold(p.found) for p in found):
                        out.setdefault(h.key, h.en)
    return list(out.items())[:limit]


def _english(low: str) -> bool:
    """An English word in the text: Oxford has it, but not as Spanish."""
    return bool(oxford.headwords(low)) and not oxford.word_entries(low)


def hard_words(text: str, prev: str, notes, found, words, w: web.Web | None, limit: int = 3) -> list[tuple[str, str, str, str]]:
    """[(word, its sentence, the one before, the one after)] whose meaning a translator has to choose: rare words with
    several senses, a Mexican one or no entry at all, and those the edition annotates. Hardest first."""
    skip = {t.fold for h in found for t in phrases.tokenize(h.found)} | {fold(x) for x, _ in words}
    noted = {t for h in notes for t in h.note.tokens if len(h.note.lemma.split()) == 1}
    skip |= {t for h in notes for t in h.note.tokens} - noted      # a note on two words (pico feo) stays a note
    sents = [s for s in re.split(r"(?<=[.?!…])\s+", text) if s.strip()]
    out: dict[str, tuple[float, int]] = {}
    for i, sentence in enumerate(sents):
        for t in phrases.tokenize(sentence):
            if t.fold in phrases.FUNCTION or len(t.low) < 4 or t.low in out or t.fold in skip:
                continue
            if t.fold in noted:
                out[t.low] = (9, i)
            elif not t.raw[0].isupper() and not t.low.endswith("mente") and is_rare(t.low) and not _english(t.low):
                senses = [s for e in oxford.word_entries(t.low)[:2] for s in e.senses if s.kind == "sense" and
                          (s.groups or s.examples) and (s.region in ("mx", "latam") or not phrases._ELSEWHERE.search(" ".join(s.labels)))]
                regional = any(s.region == "mx" for s in senses) or any(
                    web.regional_senses(w.cached("asale", x), known=True) for x in (web_words(t.low)[:1] if w else []))
                rank = WIKTIONARY.rank(t.low, *phrases.lemmas(t.low))
                if senses and not regional and (len(senses) == 1 or rank <= HARD_RANK or any(    # or a look-alike: fanática
                        fold(x).removeprefix("to ").startswith(t.fold[:4]) for s in senses for x in s.trans)):
                    continue
                out[t.low] = (2 * regional + 2 * (not senses) + min(3, rank / 8000), i)
    best = sorted(out.items(), key=lambda x: -x[1][0])[:limit]
    return [(low, sents[i], sents[i - 1] if i else prev, sents[i + 1] if i + 1 < len(sents) else "") for low, (_, i) in best]


def _short_meaning(low: str, w: web.Web | None) -> str:
    """What a rare regional word can mean, when that is short and clear: "tenement house (in Mexico; elsewhere neighborhood)".
    "" for words with many senses (rajar, agachar): one of them alone would mislead the translator."""
    own = {fold(low), *map(fold, inflection_candidates(low))}
    entries = [e for e in oxford.word_entries(low) if fold(e.headword) in own and not e.is_verb]
    senses = [s for e in entries for s in e.senses if s.kind == "sense" and s.groups and
              not (s.labels and phrases._ELSEWHERE.search(" ".join(s.labels)) and s.region not in ("mx", "latam"))]
    if len(senses) > 2 or not entries and oxford.word_entries(low) \
            or any(s.kind == "sense" and s.examples and not s.groups for e in entries for s in e.senses):
        return ""
    mx = [s for x in (web_words(low)[:1] if w else []) for s in web.regional_senses(w.cached("asale", x), known=True, limit=9)]
    if len(mx) == 1 and len(senses) < 2:
        return web.sense_line(mx[0])[:130]
    here = [s for s in senses if s.region == "mx"]
    if here:
        plain = [re.sub(r"\s*\((?:US|British) English\)", "", ", ".join(s.groups[0].trans[:1]))
                 for s in here[:1] + [s for s in senses if s not in here]]
        return f"{plain[0]} (in Mexico" + (f"; elsewhere {plain[1]})" if len(plain) > 1 else ")")
    return "" if senses else next((s.en[:80] for s in WIKTIONARY.word(low, *inflection_candidates(low)) if s.mexico), "")


# ----------------------------------------------------------------------------- a page (background lookups)

_NAME = re.compile(r"(?<![.!?…:»”\"—\-¿¡«“]\s)(?<![—\-¿¡«“\"\n])(?<!^)\b([A-ZÁÉÍÓÚÑ][a-záéíóúñü]+(?: (?:(?:de|del|la|las|los|y) )*"
                   r"[A-ZÁÉÍÓÚÑ][a-záéíóúñü]+)*)")


def read_ahead(text: str) -> None:
    """Read the Oxford entries of a page's words (cached in memory afterwards), in small steps."""
    for low in dict.fromkeys(t.low for t in phrases.tokenize(text) if t.fold not in phrases.FUNCTION):
        oxford.word_entries(low)
        time.sleep(0.002)                              # leave room for a click in between


def _public_name(name: str, book: str) -> bool:
    """Worth asking Wikipedia: not a character of the book (first names, the title) nor an everyday word."""
    if fold(name) in fold(book) or fold(book) in fold(name):
        return False
    if " " in name:
        return True
    senses = WIKTIONARY.word(name)
    return not any(re.search(r"given name|surname|diminutive", s.en) for s in senses) and not oxford.headwords(name.lower())


def page_words(text: str, book: str = "") -> tuple[list[str], list[str]]:
    """(words for the americanisms dictionary, names for Wikipedia) of a page, most useful first."""
    seen: dict[str, tuple] = {}
    for t in phrases.tokenize(text):
        if t.fold in phrases.FUNCTION or len(t.low) < 4 or t.raw[0].isupper() or t.low.endswith("mente") or t.low in seen:
            continue
        rank = WIKTIONARY.rank(t.low, *phrases.lemmas(t.low))
        if is_rare(t.low):
            if _english(t.low):
                continue
            seen[t.low] = (bool(oxford.headwords(t.low)), -rank)       # words Oxford does not know, then the rarest
    words = [x for low in sorted(seen, key=seen.get) for x in web_words(low)[:1]]
    names = [n for n in dict.fromkeys(m.strip() for m in _NAME.findall(text)) if len(n) > 3 and _public_name(n, book)]
    return list(dict.fromkeys(words))[:25], names[:8]
