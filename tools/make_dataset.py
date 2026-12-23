#!/usr/bin/env python
"""Distillation dataset for QLoRA-tuning the local Gemma 4 E4B on this app's three tasks.

DeepSeek (the teacher) answers exactly the inputs the app sends Gemma: word clicks taken from new
books and run through the bridge's own evidence pipeline (Oxford digest, Mexican slang glossary,
FORM / HINT / NAME lines) and prompt builders, plus sentences ("t") and paragraphs ("Shift+T") for
the translation prompt. Gemma (the student) is trained on (app prompt -> teacher answer). The
teacher's system prompts carry extra quality rules the student never sees, so their effect ends up
in the weights without lengthening the app's prompts.

  .venv/bin/python -I tools/make_dataset.py extract     # epubs -> data/training/text/<slug>.json
  .venv/bin/python -I tools/make_dataset.py select      # -> data/training/items.jsonl (local, free)
  .venv/bin/python -I tools/make_dataset.py generate --budget 0.35 [--limit N] [--allow-peak]
  .venv/bin/python -I tools/make_dataset.py review [--kind gloss] [--n 30]
  .venv/bin/python -I tools/make_dataset.py build       # -> data/training/mlx/{train,valid}.jsonl + stats.json

Books: data/training/books.json (never the evaluation books). `generate` is resumable (an answered
item is never paid for twice), stops at --budget (USD, computed from DeepSeek's usage, including
earlier runs) and refuses DeepSeek's peak hours unless --allow-peak. Book text, items and the
dataset contain excerpts of the books: they stay on this Mac.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

DATA = ROOT / "data" / "training"
BOOKS_CFG = DATA / "books.json"
TEXT_DIR = DATA / "text"
ITEMS = DATA / "items.jsonl"
RAW = DATA / "raw.jsonl"
OUT_DIR = DATA / "mlx"
EVAL_TITLES = {"pedro paramo", "el aleph", "el laberinto de la soledad"}   # held out: tests/*EVAL*.md
TEACHER = "deepseek-flash"
TARGETS = {"gloss": 3800, "translate_sentence": 400, "translate_paragraph": 350, "deep": 480}
# Share of gloss items per category (unused share flows to the best-scoring leftovers).
QUOTAS = {"slang-phrase": .05, "idiom": .12, "slang": .08, "hint": .02, "mx": .14, "clitic": .10,
          "rare": .15, "derived": .05, "name": .03, "plain": .26}
WORD = re.compile(r"[^\W\d_]+")
# Measured per-request cost at peak prices (tests/DEEPSEEK_EVAL.md), with headroom; off-peak is half.
EST_PEAK = {"gloss": 0.00012, "deep": 0.0005, "translate": 0.00005}
EST_PEAK_PER_WORD = 0.000003          # translations: extra per source word

TEACHER_RULES = {
    "gloss": """Answer-quality rules (they also hold for the examples above):
- Line 1 glosses the TERM itself, a word or short phrase in the person, number and tense it has here;
  never translate the whole sentence.
- Idioms and Mexican expressions get their idiomatic meaning, not a word-for-word one.
- Use only what the SENTENCE and CONTEXT say; never invent people, places or objects.
- Never mention the evidence or where it comes from (OXFORD, FORM, HINT, MEXICAN USAGE, EDITOR'S NOTE,
  NAME, "the dictionary", "the entry", "the note"): state the facts about the word directly.
- In line 2 state only facts you are sure of; leave out etymology or history you are not certain about.""",
    "deep": """Answer-quality rules:
- Every line is about the TERM as used in this SENTENCE and is accurate; when unsure of a detail, leave it out.
- Never mention the evidence or its labels (OXFORD, FORM, HINT, MEXICAN USAGE, EDITOR'S NOTE, NAME).
- Similar: real, common expressions only. Example: a new, natural Mexican Spanish sentence, then — and its
  English translation.""",
    "translate": """- Translate every sentence, in order; never summarize, skip or add anything.""",
}


# --------------------------------------------------------------------------- books

def load_cfg() -> list[dict]:
    from bridge.spanish import fold
    books = json.loads(BOOKS_CFG.read_text())["books"]
    for b in books:
        if fold(b["title"]) in EVAL_TITLES:
            sys.exit(f"{b['title']} is an evaluation book: it must not be used for training")
    return books


_SPLIT = re.compile(r"(?<=[.?!…»])\s+(?=[—\-¿¡«\"A-ZÁÉÍÓÚÑ»])")   # as tests/eval_book.py (LUTE-like)
_ROMAN = re.compile(r"^(?:[IVXLC]+|\d+)\.?$")


def _is_heading(p: str) -> bool:
    words = p.split()
    letters = [c for c in p if c.isalpha()]
    if _ROMAN.match(p):
        return True
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.6 and len(words) <= 14:
        return True                                    # LAS DOS VENGANZAS, INGREDIENTES:
    if len(words) <= 6 and not re.search(r"[.?!…»”\"]$", p) and not p.startswith(("—", "-", "«")):
        return True                                    # recipe titles, "I. Enero", ingredient lines
    return False


def clean_paragraphs(text: str) -> list[list[str]]:
    paras = []
    for p in text.split("\n\n"):
        p = re.sub(r"\s+", " ", p).strip()
        if not p or _is_heading(p):
            continue
        sents = [s.strip() for s in _SPLIT.split(p) if s.strip()]
        if sents:
            paras.append(sents)
    return paras


def cmd_extract(args) -> None:
    from import_scanned_epub import convert_plain
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    for b in load_cfg():
        text, stats = convert_plain(b["epub"], b["first"], b["last"])
        paras = clean_paragraphs(text)
        n_s = sum(map(len, paras))
        n_w = sum(len(s.split()) for p in paras for s in p)
        (TEXT_DIR / f"{b['slug']}.json").write_text(
            json.dumps({"title": b["title"], "paragraphs": paras}, ensure_ascii=False))
        print(f"{b['slug']:30} {stats['words']:7} words in the epub range -> {n_w:7} kept, "
              f"{len(paras):5} paragraphs, {n_s:6} sentences")


@dataclass
class Sent:
    book: str
    title: str
    text: str
    prev: str
    next: str
    para: int


def load_sentences() -> tuple[list[Sent], dict[str, tuple[str, list[list[str]]]]]:
    sents, paras_by_book = [], {}
    for b in load_cfg():
        paras = json.loads((TEXT_DIR / f"{b['slug']}.json").read_text())["paragraphs"]
        paras_by_book[b["slug"]] = (b["title"], paras)
        flat = [(pi, s) for pi, p in enumerate(paras) for s in p]
        for k, (pi, s) in enumerate(flat):
            sents.append(Sent(b["slug"], b["title"], s, flat[k - 1][1] if k else "",
                              flat[k + 1][1] if k + 1 < len(flat) else "", pi))
    return sents, paras_by_book


# --------------------------------------------------------------------------- selection

def _id(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:16]


def _initial(s: str, off: int) -> bool:
    return not s[:off].strip(" —-¿¡«\"'“(")


def _good(s: Sent) -> bool:
    n = len(s.text.split())
    return 5 <= n <= 60 and sum(c.isdigit() for c in s.text) < 6


def _span(sentence: str, toks: list[str]) -> str | None:
    """Surface text of a folded token sequence inside the sentence (what a drag-select would give)."""
    from bridge.spanish import fold
    ms = list(WORD.finditer(sentence))
    ft = [fold(m.group()) for m in ms]
    n = len(toks)
    for k in range(len(ft) - n + 1):
        if ft[k:k + n] == toks:
            return sentence[ms[k].start():ms[k + n - 1].end()]
    return None


def cmd_select(args) -> None:
    import spanish_bridge as sb
    from bridge import grammar, oxford, prompts
    from bridge.slang import GLOSSARY
    from bridge.spanish import PLACEHOLDERS, STOPWORDS, clean_text, contains_phrase, fold, fold_tokens

    rnd = random.Random(args.seed)
    tgt = {k: round(v * args.scale) for k, v in TARGETS.items()}
    sents, paras_by_book = load_sentences()
    print(f"{len(sents)} sentences from {len(paras_by_book)} books")

    freq: Counter = Counter()
    occ: dict[str, list[tuple[int, str, int]]] = defaultdict(list)    # type -> (sentence, surface, offset)
    for i, s in enumerate(sents):
        for m in WORD.finditer(s.text):
            f = fold(m.group())
            freq[f] += 1
            occ[f].append((i, m.group(), m.start()))
    rank = {w: r for r, (w, _) in enumerate(freq.most_common())}
    single_slang = {k for k in GLOSSARY.by_key if " " not in k}
    hint_words = {"hasta", "siempre", "dejes", "deje", "dejen", "dejar"}
    types = [t for t in occ if len(t) >= 3 and t not in STOPWORDS]

    # ---- per word type: Oxford features (and the idioms listed under it)
    t0 = time.time()
    feats: dict[str, dict] = {}
    idioms: dict[str, list[tuple[list[str], str, str]]] = {}            # type -> (tokens, idiom, region)
    for n, t in enumerate(types):
        forms = Counter(w for _, w, _ in occ[t])
        surf = forms.most_common(1)[0][0]
        caps = sum(c for w, c in forms.items() if w[:1].isupper()) / sum(forms.values())
        named = caps >= 0.8 and any(w[:1].isupper() and not _initial(sents[i].text, o) for i, w, o in occ[t])
        lk = oxford.lookup(surf if named else surf.lower())
        senses = [s for e in lk.entries for s in e.senses if s.trans]
        heads = {fold(e.headword) for e in lk.entries if not e.is_xref_only}
        feats[t] = dict(surface=surf, name=named, source=lk.source, rank=rank[t],
                        mx=any(s.region == "mx" for s in senses), latam=any(s.region == "latam" for s in senses),
                        inflected=bool(lk.entries) and t not in heads, clitic=bool(oxford.clitic_form(lk)),
                        derived=bool(lk.form_hint), heads=tuple(e.headword for e in lk.entries))
        ids = []
        for e in lk.entries:
            if e.source != "oxford":
                continue
            for s in e.senses:
                if s.kind == "idiom" and s.idiom:
                    it = [x for x in fold_tokens(s.idiom) if x not in PLACEHOLDERS]
                    if len(it) >= 2:
                        ids.append((it, s.idiom, s.region))
        if ids:
            idioms[t] = ids
        if n % 4000 == 3999:
            print(f"  {n + 1}/{len(types)} word types looked up ({time.time() - t0:.0f} s)")
    print(f"{len(types)} word types, {sum(map(len, idioms.values()))} Oxford idioms indexed "
          f"({time.time() - t0:.0f} s)")

    def base(f: dict) -> float:
        if f["name"]:
            return 0.5
        sc = {"none": 3.0, "larousse": 2.5}.get(f["source"], 0.0)
        sc += 4 * f["mx"] + f["latam"] + 3 * f["clitic"] + 2 * f["derived"] + 0.5 * f["inflected"]
        r = f["rank"]
        return sc + (1.0 if r > 3000 else 0.5 if r > 800 else -2.0)

    # ---- word candidates: up to 3 occurrences per type, in usable sentences
    pool: list[dict] = []
    for t, f in feats.items():
        if f["rank"] < 150 and t not in single_slang and t not in hint_words:
            continue                                   # the most frequent words: learners know them
        occs = [o for o in occ[t] if _good(sents[o[0]])]
        rnd.shuffle(occs)
        occs.sort(key=lambda o: not 6 <= len(sents[o[0]].text.split()) <= 45)
        b = base(f)
        for i, w, off in occs[:3]:
            s = sents[i]
            slang = GLOSSARY.match(w, s.text, f["heads"])
            hint = grammar.hints(w, s.text)
            name = sb.is_name(w, s.text)
            cat = ("hint" if hint else "slang" if slang else "name" if (name or f["name"]) else
                   "clitic" if f["clitic"] else "mx" if f["mx"] else
                   "rare" if f["source"] in ("none", "larousse") else "derived" if f["derived"] else "plain")
            pool.append(dict(group=t, lemma="L:" + fold(f["heads"][0]) if f["heads"] else t, sent=i, term=w, cat=cat,
                             score=b + 5 * bool(slang) + 5 * bool(hint) + rnd.random() * 1.5))

    # ---- phrase candidates: Mexican slang phrases and Oxford idioms occurring in a sentence
    for i, s in enumerate(sents):
        if not _good(s):
            continue
        st = fold_tokens(s.text)
        for toks, key, e in GLOSSARY.phrases:
            if contains_phrase(st, toks) and GLOSSARY._ctx_ok(e, s.text):
                span = _span(s.text, toks)
                if span:
                    pool.append(dict(group="P:" + key, lemma="P:" + key, sent=i, term=span, cat="slang-phrase",
                                     score=8 + rnd.random()))
        for t in set(st):
            for toks, idiom, region in idioms.get(t, ()):
                if contains_phrase(st, toks):
                    span = _span(s.text, toks)
                    if span and len(span.split()) <= 6:
                        pool.append(dict(group="I:" + " ".join(toks), lemma="I:" + " ".join(toks), sent=i,
                                         term=span, cat="idiom",
                                         score=6 + 2 * (region == "mx") + rnd.random()))

    # ---- pick gloss items by category quota; at most 2 per word type / expression
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for c in pool:
        by_cat[c["cat"]].append(c)
    for v in by_cat.values():
        v.sort(key=lambda c: -c["score"])
    print("candidates:", {k: len(v) for k, v in sorted(by_cat.items())})
    used: Counter = Counter()             # per spelling / expression: at most 2 contexts
    used_lemma: Counter = Counter()       # per lemma (jalaba, jalándome, jalar…): at most 3
    seen: set[tuple[int, str]] = set()
    chosen: list[dict] = []

    def take(cands: list[dict], n: int) -> None:
        for c in cands:
            if n <= 0:
                break
            k = (c["sent"], fold(c["term"]))
            if used[c["group"]] >= 2 or used_lemma[c["lemma"]] >= 3 or k in seen:
                continue
            used[c["group"]] += 1
            used_lemma[c["lemma"]] += 1
            seen.add(k)
            chosen.append(c)
            n -= 1

    for cat, q in QUOTAS.items():
        take(by_cat.get(cat, []), round(q * tgt["gloss"]))
    rest = sorted((c for v in by_cat.values() for c in v), key=lambda c: -c["score"])
    take(rest, tgt["gloss"] - len(chosen))

    # ---- build the app's exact inputs
    items: list[dict] = []
    ev_cache: dict[int, tuple] = {}

    def ctx(c: dict):
        s = sents[c["sent"]]
        term, sentence, prev, nxt = sb._ctx(c["term"], s.text, s.prev[:300], s.next[:300])
        return s, term, sentence, prev, nxt, sb.evidence(term, sentence, s.title)

    t0 = time.time()
    for c in chosen:
        s, term, sentence, prev, nxt, ev = ctx(c)
        ev_cache[id(c)] = (s, term, sentence, prev, nxt, ev)
        two = oxford.wants_note(ev.lk, bool(ev.slang) or bool(ev.notes))
        items.append(dict(
            id=_id("gloss", s.title, term, sentence), kind="gloss", book=s.book, title=s.title, term=term,
            cat=c["cat"], score=round(c["score"], 3), wants_note=two, max_tokens=64 if two else 20,
            stop=None if two else ["\n"], temperature=0.1,
            evidence=dict(method=ev.lk.method, source=ev.lk.source, slang=[h.key for h in ev.slang],
                          form=ev.form, hints=list(ev.hints), name=ev.name),
            messages=prompts.gloss_messages(term, sentence, prev=prev, nxt=nxt, **ev.prompt_kw())))

    # deep explain: the most interesting chosen words, one per word type / expression
    deep_groups: set[str] = set()
    for c in sorted(chosen, key=lambda c: -c["score"]):
        if len(deep_groups) >= tgt["deep"]:
            break
        if c["cat"] in ("plain", "name") or c["lemma"] in deep_groups:
            continue
        deep_groups.add(c["lemma"])                   # one deep explanation per lemma / expression
        s, term, sentence, prev, nxt, ev = ev_cache[id(c)]
        items.append(dict(
            id=_id("deep", s.title, term, sentence), kind="deep", book=s.book, title=s.title, term=term,
            cat=c["cat"], score=round(c["score"], 3), max_tokens=280, stop=None, temperature=0.3,
            messages=prompts.deep_messages(term, sentence, prev=prev, nxt=nxt, book=s.title, **ev.prompt_kw())))
    print(f"evidence for {len(chosen)} clicks in {time.time() - t0:.0f} s")

    # ---- translations: single sentences ("t") and paragraphs ("Shift+T")
    def tr_item(kind: str, title: str, book: str, text: str, prev: str) -> dict:
        text = clean_text(text)[:6000]
        prev = clean_text(prev if len(text) < 400 else "")[:300]
        return dict(id=_id(kind, title, text), kind=kind, book=book, title=title, term="", cat=kind,
                    score=rnd.random(), max_tokens=min(1500, 48 + int(len(text.split()) * 2.6)), stop=None,
                    temperature=0.2, words=len(text.split()),
                    messages=prompts.translate_messages(text, prev, title, []))

    sent_pool = [s for s in sents if _good(s) and len(s.text.split()) >= 8]
    for s in rnd.sample(sent_pool, min(len(sent_pool), tgt["translate_sentence"])):
        items.append(tr_item("translate_sentence", s.title, s.book, s.text, s.prev))
    para_pool = []
    for book, (title, paras) in paras_by_book.items():
        for pi, p in enumerate(paras):
            text = " ".join(p)
            n = len(text.split())
            if len(p) >= 2 and 25 <= n <= 160 and sum(ch.isdigit() for ch in text) < 8:
                prev = paras[pi - 1][-1] if pi else ""
                para_pool.append((title, book, text, prev))
    for title, book, text, prev in rnd.sample(para_pool, min(len(para_pool), tgt["translate_paragraph"])):
        items.append(tr_item("translate_paragraph", title, book, text, prev))

    # ---- order: best first within each kind, kinds interleaved (a budget stop trims every kind)
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_kind[it["kind"]].append(it)
    for v in by_kind.values():
        v.sort(key=lambda x: -x["score"])
        for k, it in enumerate(v):
            it["order"] = round((k + 0.5) / len(v), 6)
    items.sort(key=lambda x: (x["order"], x["kind"]))
    ITEMS.parent.mkdir(parents=True, exist_ok=True)
    with ITEMS.open("w") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    kinds = Counter(it["kind"] for it in items)
    g = [it for it in items if it["kind"] == "gloss"]
    est = sum(_est(it) for it in items)
    print(f"\nwrote {len(items)} items -> {ITEMS.relative_to(ROOT)}: {dict(kinds)}")
    print("gloss categories:", dict(Counter(it["cat"] for it in g).most_common()))
    print(f"gloss with a second line allowed: {sum(it['wants_note'] for it in g)}/{len(g)}")
    print("by book:", dict(Counter(it["book"] for it in items).most_common()))
    print(f"estimated teacher cost: ${est / 2:.3f} off-peak (${est:.3f} peak)")


def _kind(it: dict) -> str:
    return "translate" if it["kind"].startswith("translate") else it["kind"]


def _est(it: dict) -> float:
    """Pessimistic peak-price cost estimate of one teacher request."""
    k = _kind(it)
    return EST_PEAK[k] + (EST_PEAK_PER_WORD * it.get("words", 0) if k == "translate" else 0)


# --------------------------------------------------------------------------- teacher

def teacher_messages(it: dict) -> list[dict]:
    msgs = [dict(m) for m in it["messages"]]
    msgs[0]["content"] = msgs[0]["content"] + "\n\n" + TEACHER_RULES[_kind(it)]
    return msgs


def teacher_request(it: dict) -> dict:
    k = _kind(it)
    max_tokens = {"gloss": 32 if it.get("stop") else 96, "deep": 420}.get(k, it["max_tokens"] + 64)
    body = {"model": TEACHER, "messages": teacher_messages(it), "max_tokens": max_tokens,
            "temperature": it["temperature"], "thinking": {"type": "disabled"}, "stream": False}
    if it.get("stop"):
        body["stop"] = it["stop"]
    return body


def load_raw() -> dict[str, dict]:
    out = {}
    if RAW.exists():
        for line in RAW.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


async def _generate(args) -> None:
    import httpx
    from bridge import online

    items = [json.loads(x) for x in ITEMS.read_text().splitlines() if x.strip()]
    kinds = set(args.kinds.split(",")) if args.kinds else None
    raw = load_raw()
    spent0 = sum(r.get("cost") or 0 for r in raw.values())
    todo = [it for it in items if it["id"] not in raw and (not kinds or _kind(it) in kinds)]
    if args.limit:
        todo = todo[:args.limit]
    key = online.KeySource().get()
    if not key:
        sys.exit("no DeepSeek key (DEEPSEEK_API_KEY or Keychain item deepseek-api-key)")
    if online.is_peak() and not args.allow_peak:
        sys.exit("DeepSeek peak hours now (Mon-Fri 01:00-04:00 and 06:00-10:00 UTC, double price): "
                 "rerun off-peak or pass --allow-peak")
    print(f"{len(todo)} items to generate; already done {len(raw)} (${spent0:.4f}); budget ${args.budget:.2f}")

    state = {"spent": spent0, "reserved": 0.0, "done": 0, "errors": 0, "stop": ""}
    lock = asyncio.Lock()
    sem = asyncio.Semaphore(args.concurrency)
    headers = {"Authorization": f"Bearer {key}"}
    t_start = time.time()
    fh = RAW.open("a")

    async def one(client: httpx.AsyncClient, it: dict, reserve: float) -> None:
        try:
            body = teacher_request(it)
            for attempt in range(4):
                try:
                    r = await client.post("/chat/completions", json=body, headers=headers)
                except httpx.HTTPError as e:
                    err = f"{type(e).__name__}"
                else:
                    if r.status_code == 200:
                        data = r.json()
                        ch = data["choices"][0]
                        usage = data.get("usage") or {}
                        peak = online.is_peak()
                        cost = online.cost_usd(TEACHER, usage)
                        rec = {"id": it["id"], "kind": it["kind"], "output": (ch["message"].get("content") or ""),
                               "finish": ch.get("finish_reason"), "usage": usage, "cost": round(cost, 8),
                               "peak": peak, "model": data.get("model"), "t": round(time.time())}
                        async with lock:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fh.flush()
                            state["spent"] += cost
                            state["done"] += 1
                            if state["done"] % 200 == 0:
                                rate = state["done"] / (time.time() - t_start)
                                print(f"  {state['done']}/{len(todo)} done, ${state['spent']:.4f} spent, "
                                      f"{rate:.1f} req/s, {state['errors']} errors", flush=True)
                        return
                    if r.status_code in (401, 402):
                        state["stop"] = f"HTTP {r.status_code}: {r.text[:200]}"
                        return
                    err = f"HTTP {r.status_code}"
                    if r.status_code in (400, 422):
                        print(f"  bad request for {it['id']}: {r.text[:200]}")
                        break
                await asyncio.sleep(2 ** attempt)
            state["errors"] += 1
            print(f"  failed {it['id']} ({it['kind']}): {err}")
        finally:
            state["reserved"] -= reserve
            sem.release()

    async with httpx.AsyncClient(base_url=online.DEEPSEEK_URL, timeout=httpx.Timeout(120, connect=10),
                                 limits=httpx.Limits(max_connections=args.concurrency + 4),
                                 trust_env=False) as client:
        tasks = []
        warmed: set[str] = set()
        for it in todo:
            if state["stop"]:
                break
            if online.is_peak() and not args.allow_peak:
                state["stop"] = "peak hours started"
                break
            reserve = _est(it) * (1.0 if online.is_peak() else 0.5)
            if state["spent"] + state["reserved"] + reserve > args.budget:
                state["stop"] = f"budget ${args.budget:.2f} reached"
                break
            await sem.acquire()
            state["reserved"] += reserve
            task = asyncio.create_task(one(client, it, reserve))
            tasks.append(task)
            if _kind(it) not in warmed:      # first request of a prompt alone: fills DeepSeek's context cache
                warmed.add(_kind(it))
                await task
        await asyncio.gather(*tasks)
    fh.close()
    took = time.time() - t_start
    print(f"\ndone {state['done']} in {took:.0f} s; spent this run ${state['spent'] - spent0:.4f}, "
          f"total ${state['spent']:.4f}; errors {state['errors']}"
          + (f"; stopped: {state['stop']}" if state["stop"] else ""))


def cmd_generate(args) -> None:
    asyncio.run(_generate(args))


# --------------------------------------------------------------------------- review / build

# Answers must not talk about the evidence lines (the deep-explain label "**Form:**" is fine).
_META_LABELS = re.compile(r"\b(?:OXFORD|EDITOR'S NOTE|MEXICAN USAGE|FORM:|HINT:|NAME:)")
_META_WORDS = re.compile(r"\boxford\b|editor'?s note|\bthe (?:dictionary|glossary|evidence)\b|"
                         r"\b(?:dictionary|the) entry\b|\b(?:form|slang|usage|grammar) (?:note|line|label)\b|"
                         r"\bthe (?:note|hint) (?:says|explains|confirms|gives|notes|mentions|reads)\b", re.I)
_DEEP_LABELS = ("**Meaning:**", "**Form:**", "**Mexico:**", "**Similar:**", "**Example:**")


def clean_answer(it: dict, text: str) -> tuple[str | None, str]:
    """Normalize a teacher answer to the app's format; (None, reason) if it is not usable."""
    k = _kind(it)
    text = (text or "").strip()
    if not text:
        return None, "empty"
    if _META_LABELS.search(text) or _META_WORDS.search(text):
        return None, "mentions evidence"
    if k == "gloss":
        lines = [ln.strip().replace("**", "") for ln in text.splitlines() if ln.strip()]
        first = lines[0].strip(" \"'“”")
        if len(first.split()) > 14:
            return None, "line 1 too long"
        if not it.get("wants_note"):
            return first, ""
        note = [re.sub(r"^[·•\-*]\s*", "· ", ln) for ln in lines[1:2]]
        if note and not note[0].startswith("· "):
            note = ["· " + note[0]]
        return "\n".join([first, *note]), ""
    if k == "deep":
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) != 5 or any(not ln.startswith(lab) for ln, lab in zip(lines, _DEEP_LABELS)):
            return None, "not the five deep-explain lines"
        return "\n".join(lines), ""
    src = it["messages"][1]["content"].split("Translate:\n", 1)[-1]
    if re.match(r"(?i)(here is|here's|sure|translation:)", text):
        return None, "preamble"
    ratio = len(text.split()) / max(1, len(src.split()))
    if not 0.6 <= ratio <= 2.2:
        return None, f"length ratio {ratio:.2f}"
    return text, ""


def cmd_review(args) -> None:
    items = {json.loads(x)["id"]: json.loads(x) for x in ITEMS.read_text().splitlines() if x.strip()}
    raw = list(load_raw().values())
    rnd = random.Random(args.seed)
    rows = [r for r in raw if r["id"] in items and (not args.kind or _kind(items[r["id"]]) == args.kind)]
    for r in rnd.sample(rows, min(args.n, len(rows))):
        it = items[r["id"]]
        ans, why = clean_answer(it, r["output"])
        tag = f"DROP ({why})" if ans is None else "ok"
        ev = it.get("evidence") or {}
        info = " ".join(f"{k}={v}" for k, v in ev.items() if v and k in ("method", "slang", "form", "hints", "name"))
        print(f"[{it['kind']}/{it['cat']}] {it['term'] or it['title']}  {info}  -> {tag}\n    "
              + (r["output"] or "").replace("\n", "\n    ") + "\n")


def cmd_build(args) -> None:
    import glob

    from mlx_lm.utils import load_tokenizer
    snap = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--mlx-community--"
                                "gemma-4-E4B-it-qat-4bit/snapshots/*")))[-1]
    tok = load_tokenizer(Path(snap))
    items = {json.loads(x)["id"]: json.loads(x) for x in ITEMS.read_text().splitlines() if x.strip()}
    raw = load_raw()
    kept, drops = [], Counter()
    lengths: dict[str, list[int]] = defaultdict(list)
    for r in raw.values():
        it = items.get(r["id"])
        if not it:
            continue
        if r.get("finish") not in ("stop", None) and not (it.get("stop") and r.get("finish") == "stop"):
            drops[f"{_kind(it)}: finish {r.get('finish')}"] += 1
            continue
        ans, why = clean_answer(it, r["output"])
        if ans is None:
            drops[f"{_kind(it)}: {why}"] += 1
            continue
        n = len(tok.encode(ans, add_special_tokens=False))
        if n + 1 > it["max_tokens"]:                  # the app would cut it (end-of-turn token included)
            drops[f"{_kind(it)}: longer than the app's max_tokens"] += 1
            continue
        lengths[it["kind"]].append(n)
        kept.append({"id": it["id"], "kind": it["kind"],
                     "messages": it["messages"] + [{"role": "assistant", "content": ans}]})
    seen, uniq = set(), []
    for ex in kept:                                   # identical prompts: keep one
        k = (ex["messages"][1]["content"], ex["kind"])
        if k not in seen:
            seen.add(k)
            uniq.append(ex)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, valid = [], []
    for ex in uniq:
        (valid if int(ex["id"][:8], 16) % 100 < args.valid_pct else train).append(ex)
    rnd = random.Random(args.seed)
    rnd.shuffle(train)
    for name, rows in (("train", train), ("valid", valid)):
        with (OUT_DIR / f"{name}.jsonl").open("w") as fh:
            for ex in rows:
                fh.write(json.dumps({"messages": ex["messages"]}, ensure_ascii=False) + "\n")
    cost = sum(r.get("cost") or 0 for r in raw.values())
    stats = {"built": time.strftime("%Y-%m-%d %H:%M"), "teacher": TEACHER, "raw": len(raw),
             "kept": len(uniq), "train": len(train), "valid": len(valid),
             "by_kind": dict(Counter(ex["kind"] for ex in uniq)), "dropped": dict(drops.most_common()),
             "answer_tokens": {k: {"median": sorted(v)[len(v) // 2], "max": max(v)} for k, v in lengths.items()},
             "teacher_cost_usd": round(cost, 4),
             "books": dict(Counter(items[ex["id"]]["book"] for ex in uniq).most_common())}
    (DATA / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, indent=1, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("extract")
    p = sub.add_parser("select")
    p.add_argument("--scale", type=float, default=1.0, help="multiply the item targets")
    p.add_argument("--seed", type=int, default=7)
    p = sub.add_parser("generate")
    p.add_argument("--budget", type=float, required=True, help="USD cap for all runs together")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--kinds", default="", help="gloss,deep,translate (default: all)")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--allow-peak", action="store_true")
    p = sub.add_parser("review")
    p.add_argument("--kind", choices=["gloss", "deep", "translate"])
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("build")
    p.add_argument("--valid-pct", type=int, default=4)
    p.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    {"extract": cmd_extract, "select": cmd_select, "generate": cmd_generate, "review": cmd_review,
     "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
