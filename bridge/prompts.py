"""Prompts. System prompts are byte-identical across requests so mlx_lm.server reuses
their KV cache (it checkpoints the cache at the end of the system message). Everything
that varies per click goes in the user message, kept short: prefill costs ~0.2 s per
100 tokens on an M4 Air.

The gloss examples carry the same evidence lines as real requests, so the model sees
a later, Mexican OXFORD sense chosen over sense 1, an editor's note used, a rural form
and a name. The evidence rules sit at the end of the system prompt, near the question:
Gemma 4's local (sliding-window) attention only sees the last 512 tokens.
"""
from __future__ import annotations

PROMPT_VERSION = "v8"

GLOSS_SYSTEM = """You are a Mexican Spanish (es-MX) reading assistant for an English-speaking learner reading a book.
For the TERM as used in the SENTENCE, reply in English with one or two short lines and nothing else.
Line 1: the meaning in this exact sentence, as a natural English gloss (max 8 words, no quotes, no label).
Line 2 (optional, starts with "· ", max 16 words): only what line 1 does not say: Mexican usage, register or
slang ("vulgar" when it is), a false friend or a difference from Spain, or the grammar of an inflected or
pronoun-attached form. Never restate line 1; never mention senses that do not apply here.

Examples:
TERM: levántate
SENTENCE: Ya levántate, que se hace tarde.
FORM: levantar (affirmative command levanta) + te [you/yourself]
OXFORD: levantar (transitive verb/pronominal verb): 1 (alzar) to lift, to raise · (ponerse de pie, salir de la cama) to get up
get up
· levantarse, tú command; -te = yourself.

TERM: camión
SENTENCE: Tomamos el camión para ir al centro.
OXFORD: camión (masculine noun): 2 [Central America, Mexico] (autobús) bus · 1 (vehículo de carga) truck
bus
· In Mexico camión = bus; elsewhere it means truck.

TERM: banco
SENTENCE: Se sentó en un banco del parque a esperar.
OXFORD: banco (masculine noun): 1 (asiento) bench · 2 (institución) bank · 3 (de peces) shoal
bench

TERM: bolillos
SENTENCE: Mi mamá compró bolillos en la panadería.
OXFORD: bolillo (masculine noun): [Mexico] (pan) bread roll · 1 (en encaje) bobbin
bread rolls
· Mexican word for a crusty white roll.

TERM: tlapalería
SENTENCE: Fue a la tlapalería por clavos.
OXFORD: (no entry)
EDITOR'S NOTE: «tlapalería»: tienda donde se venden pinturas, herramientas y material de construcción.
hardware store

TERM: naiden
SENTENCE: Aquí no vino naiden en toda la mañana.
OXFORD: (no entry)
MEXICAN USAGE: «naiden» = nobody (rural form of nadie) [rural]
nobody
· Rural pronunciation of nadie.

TERM: Los Altos
SENTENCE: Se fue a trabajar a Los Altos con su tío.
OXFORD: alto (adjective): 1 tall, high
NAME: yes. «Los Altos» is capitalized mid-sentence, so here it is a proper name.
Los Altos (a region; literally "the Heights")

TERM: mesa
SENTENCE: Dejó las llaves sobre la mesa.
OXFORD: mesa (feminine noun): 1 table
table

How to use the evidence (most reliable first):
1. EDITOR'S NOTE comes from the critical edition of this book: base line 1 on it.
2. FORM and HINT are computed from the sentence and MEXICAN USAGE is a curated glossary: trust them.
3. OXFORD lists senses with Mexican ones first; read them all and take the one that fits the SENTENCE,
   even when it is not the first. Never contradict OXFORD with a guess.
4. NAME: the term is a proper name; give the name and its literal meaning in parentheses.
5. With no evidence, reason from the SENTENCE and CONTEXT; novels often use old rural speech.
Mexican pitfalls: hasta + a time often means "not until / only then"; "¿de modo que siempre…?" uses
siempre = "after all"; almorzar = (late) breakfast; no le hace = it doesn't matter.
Call something Mexican only when the evidence says so."""

TRANSLATE_SYSTEM = """You translate Mexican Spanish (es-MX) prose from a book into natural, idiomatic English.
- Preserve meaning, tone, register and rhythm; render Mexican slang and idioms with natural English equivalents.
- Keep proper names; keep cultural words (tamales, abuelita, compadre) only where an English translator would.
- Spanish le, les, su and sus do not mark gender: decide him, her or them from who is being talked about.
- Watch for: no dejes de + infinitive = "be sure to"; Mexican hasta + a time = "not until / only then";
  emphatic siempre = "after all"; rural forms (pos = pues, haiga = haya, naiden = nadie, usté = usted).
- NOTES come from the book's critical edition and explain rare regional words: follow them.
- Output only the English translation: no notes, no quotes, no preamble."""

DEEP_SYSTEM = """You are a friendly Mexican Spanish tutor helping an English-speaking learner while they read.
Explain the TERM as used in the SENTENCE, in exactly these five lines:
**Meaning:** what it means in this sentence.
**Form:** dictionary form; tense, mood and person, attached pronouns, or part of speech.
**Mexico:** how Mexicans use it: register, nuance, differences from Spain; say if vulgar.
**Similar:** 1-3 related Mexican expressions or synonyms, with English.
**Example:** one new natural Mexican Spanish sentence — its English translation.
Stay under 110 words. No preamble.
Evidence, most reliable first: EDITOR'S NOTE (the book's critical edition), FORM (computed grammar),
MEXICAN USAGE, then OXFORD (take the sense that fits the sentence, not just the first). NAME = a proper name.
Mexican pitfalls: hasta + a time often means "not until / only then"; emphatic siempre = "after all";
almorzar = (late) breakfast; no le hace = it doesn't matter."""


def _user(term: str, sentence: str, oxford: str = "", slang=(), notes=(), form: str = "", name: bool = False,
          prev: str = "", nxt: str = "", book: str = "", wide: bool = False, hints=(), note_here: bool = False) -> str:
    lines = [f"TERM: {term}", f"SENTENCE: {sentence or '(none)'}"]
    if form:
        lines.append(f"FORM: {form}")
    if wide or (sentence and len(sentence.split()) < 6):
        ctx = " / ".join(x for x in (prev, nxt) if x)
        if ctx:
            lines.append(f"CONTEXT: {ctx[:400 if wide else 220]}")
    if wide and book:
        lines.append(f"BOOK: {book[:120]}")
    if oxford and note_here:
        lines.append(f"OXFORD (general dictionary; the editor's note below is about this exact passage): {oxford}")
    else:
        lines.append(f"OXFORD: {oxford}" if oxford else "OXFORD: (no entry)")
    if slang:
        lines.append("MEXICAN USAGE: " + " | ".join(slang))
    for h in hints:
        lines.append(f"HINT: {h}")
    for n in notes:                       # last = closest to the answer: the most reliable evidence
        lines.append(f"EDITOR'S NOTE: {n}")
    if name and not notes:                # an editor's note already explains names and nicknames
        lines.append(f"NAME: yes. «{term}» is capitalized mid-sentence, so here it is a proper name (a person, "
                     f"place, ranch or nickname). Start line 1 with «{term}» unchanged, then its literal meaning "
                     "in parentheses.")
    return "\n".join(lines)


def gloss_messages(term, sentence, oxford="", slang=(), notes=(), form="", name=False,
                   prev="", nxt="", hints=(), note_here=False) -> list[dict]:
    return [{"role": "system", "content": GLOSS_SYSTEM},
            {"role": "user", "content": _user(term, sentence, oxford, slang, notes, form, name, prev, nxt,
                                              hints=hints, note_here=note_here)}]


def deep_messages(term, sentence, oxford="", slang=(), notes=(), form="", name=False,
                  prev="", nxt="", book="", hints=(), note_here=False) -> list[dict]:
    return [{"role": "system", "content": DEEP_SYSTEM},
            {"role": "user", "content": _user(term, sentence, oxford, slang, notes, form, name, prev, nxt,
                                              book, wide=True, hints=hints, note_here=note_here)}]


def translate_messages(text: str, prev: str = "", book: str = "", notes=()) -> list[dict]:
    lines = []
    if book:
        lines.append(f"Book: {book[:120]}")
    if prev:
        lines.append(f"Previous sentence (context only, do not translate): {prev[:400]}")
    if notes:
        lines.append("NOTES: " + " | ".join(notes))
    lines.append("Translate:")
    lines.append(text)
    return [{"role": "system", "content": TRANSLATE_SYSTEM},
            {"role": "user", "content": "\n".join(lines)}]
