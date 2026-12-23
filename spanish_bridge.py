"""Spanish Bridge: Mexican-Spanish lookups for LUTE v3 (offline by default; DeepSeek, Google and
OpenRouter models optional).

Run:  uvicorn spanish_bridge:app --host 127.0.0.1 --port 8765   (or ./start.sh)

GET /lookup?term=&sentence=&prev=&next=&book=&page=   HTML card (Oxford instantly, gloss streams)
GET /translate?text=&prev=&book=                       HTML translation pane (streams)
GET /api/gloss | /api/deep | /api/translate            SSE streams (event: token / done / error)
GET /api/lookup                                        JSON (dictionary + slang + book notes + cached gloss)
GET|POST /api/settings                                 engine (local / online) + online model and effort
POST /api/online/check?provider=                       test a provider's connection and key (free call)
POST /api/keepwarm                                     page the model back in (sent by the reading page)
GET /, /health, /stats                                 settings page, status
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from bridge import grammar, oxford, pages, prompts
from bridge import online as ol
from bridge.booknotes import BOOKS, NoteHit
from bridge.llm import LLM, Route
from bridge.orphan_guard import start_orphan_guard
from bridge.settings import Settings
from bridge.slang import GLOSSARY, SlangHit
from bridge.spanish import clean_term, clean_text, norm_key
from bridge.store import Store, make_key

ROOT = Path(__file__).resolve().parent
MLX_URL = os.environ.get("MLX_URL", "http://127.0.0.1:8080")
MLX_MODEL = os.environ.get("MLX_MODEL", "mlx-community/gemma-4-E4B-it-qat-4bit")
MLX_ADAPTER = os.environ.get("MLX_ADAPTER", "")     # LoRA adapter the supervisor gave mlx_lm.server
DB_PATH = os.environ.get("BRIDGE_DB", str(ROOT / "data" / "bridge_cache.sqlite"))
SETTINGS_PATH = os.environ.get("BRIDGE_SETTINGS", str(ROOT / "data" / "settings.json"))
LUTE_ORIGINS = os.environ.get("LUTE_ORIGINS", "http://localhost:5001 http://127.0.0.1:5001")
_BRIDGE_PORT = urlparse(os.environ.get("BRIDGE_URL", "")).port or int(os.environ.get("BRIDGE_PORT", 8765))
ALLOWED_ORIGINS = set(LUTE_ORIGINS.split()) | {f"http://127.0.0.1:{_BRIDGE_PORT}", f"http://localhost:{_BRIDGE_PORT}"}
KEEPWARM_EVERY_S = 90
ONLINE_PROBE_EVERY_S = 180
PV = prompts.PROMPT_VERSION

log = logging.getLogger("bridge")
CSP = ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
       "connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; "
       f"frame-ancestors 'self' {LUTE_ORIGINS}")


def _adapter_id(path: str) -> str:
    """Adapter name + file time: a retrained adapter never reuses answers cached for the old one."""
    if not path:
        return ""
    p = Path(path) if Path(path).is_absolute() else ROOT / path
    f = p / "adapters.safetensors"
    return f"{p.name}@{int(f.stat().st_mtime) if f.exists() else 0}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    start_orphan_guard()
    app.state.store = Store(DB_PATH)
    app.state.settings = Settings(SETTINGS_PATH)
    app.state.online = ol.Online()        # no network traffic unless the engine is "online"
    app.state.online.google_paid = app.state.settings.google_paid
    app.state.online.on_google_billing = lambda: app.state.settings.update({"google_billing": "paid"})
    await asyncio.to_thread(app.state.online.refresh_keys)   # which providers the model menu offers
    app.state.llm = LLM(MLX_URL, MLX_MODEL, app.state.store, app.state.online, adapter=_adapter_id(MLX_ADAPTER))
    app.state.oxford_warmup_ms = oxford.warmup()
    app.state.started = time.time()
    app.state.last_warm = 0.0
    yield
    await app.state.llm.close()
    await app.state.online.close()
    app.state.store.close()


app = FastAPI(title="Spanish Bridge", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "bridge" / "static"), name="static")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    if resp.headers.get("content-type", "").startswith("text/html"):
        resp.headers["Content-Security-Policy"] = CSP
    resp.headers.setdefault("Cache-Control", "no-store")
    return resp


def _origin_ok(request: Request) -> bool:
    """State-changing calls from a browser must come from the bridge or LUTE (no CSRF from
    other sites: e.g. a page switching the bridge to online mode). curl/tests send no Origin."""
    origin = request.headers.get("origin")
    return origin is None or origin in ALLOWED_ORIGINS


# ----------------------------------------------------------------------------- evidence

@dataclass
class Evidence:
    lk: oxford.Lookup
    digest: str
    slang: list[SlangHit]
    notes: list[NoteHit]
    form: str
    name: bool

    @property
    def sig(self) -> str:                 # part of the cache key: results depend on the notes used
        return ",".join(h.note.id for h in self.notes)

    hints: tuple = ()

    def prompt_kw(self) -> dict:
        return {"oxford": self.digest, "slang": [h.prompt_line() for h in self.slang],
                "notes": [h.prompt_line() for h in self.notes], "form": self.form, "name": self.name,
                "hints": list(self.hints), "note_here": any(h.here for h in self.notes)}


def is_name(term: str, sentence: str) -> bool:
    """Capitalized and not sentence-initial ('… está la Media Luna') -> probably a name."""
    words = [w for w in term.split() if len(w) > 2]
    if not words or not all(w[:1].isupper() for w in words):
        return False
    i = sentence.find(term)
    return i > 0 and bool(re.search(r"[a-záéíóúñü,]\s*$", sentence[:i]))


def evidence(term: str, sentence: str, book: str = "") -> Evidence:
    lk = oxford.lookup(term, sentence)
    heads = tuple(e.headword for e in lk.entries)
    return Evidence(lk, oxford.digest(lk), GLOSSARY.match(term, sentence, heads),
                    BOOKS.match(book, term, sentence, heads) if book else [],
                    oxford.clitic_form(lk) or lk.form_hint, is_name(term, sentence),
                    tuple(grammar.hints(term, sentence)))


# ----------------------------------------------------------------------------- engine routing

@dataclass
class Plan:
    route: Route                          # engine that answers first
    key: str                              # its cache key
    fallback: tuple[Route, str] | None    # local route + key, used if the online request fails
    note: str                             # why an "online" request goes to the local model


def online_route(st, kind: str) -> Route | None:
    m = ol.MODELS.get(st.settings.model)
    return Route(m.provider, m.id, st.settings.effort(kind)) if m else None


def plan(request: Request, kind: str, keyfn: Callable[[str], str]) -> Plan:
    """Pick the engine for one request. keyfn(tag) -> cache key for an engine tag ("" = local)."""
    st = request.app.state
    local = st.llm.local                  # tag "" = base Gemma (old cache keys), "local:<adapter>" = LoRA
    if st.settings.engine != "online":
        return Plan(local, keyfn(local.tag), None, "")
    why = st.online.unavailable_reason(st.settings.model)
    if why:
        return Plan(local, keyfn(local.tag), None, why)
    r = online_route(st, kind)
    return Plan(r, keyfn(r.tag), (local, keyfn(local.tag)), "")


def model_menu(st) -> tuple[str, list[dict]]:
    """The card's model menu: local Gemma, then the models of every provider with a key (plus the
    selected model even if its key went missing). Returns (selected value, option groups)."""
    s = st.settings
    selected = s.model if s.engine == "online" else "local"
    keyed = st.online.keyed()
    groups = [{"label": "On this Mac", "options": [{"value": "local", "text": "Gemma 4 · local (offline)"}]}]
    for pid, info in ol.PROVIDERS.items():
        opts = [{"value": m.id, "text": m.short} for m in ol.MODELS.values()
                if m.provider == pid and (pid in keyed or m.id == selected)]
        if opts:
            groups.append({"label": info.label + ("" if pid in keyed else " (no key)"), "options": opts})
    return selected, groups


def engine_info(request: Request, p: Plan) -> dict:
    st = request.app.state
    m = ol.MODELS.get(st.settings.model)
    selected, groups = model_menu(st)
    return {"setting": st.settings.engine, "label": p.route.label, "online": p.route.online,
            "note": p.note, "forced": bool(st.settings.forced_engine),
            "model": m.label if m else st.settings.model,
            "provider": ol.PROVIDERS[m.provider].label if m else "",
            "selected": selected, "groups": groups}


# ----------------------------------------------------------------------------- helpers

def _is_passage(text: str) -> bool:
    return len(text.split()) >= 7 or bool(re.search(r"[.!?…;]\s+\S", text))


def _ctx(term, sentence, prev, nxt):
    return clean_term(term), clean_text(sentence)[:600], clean_text(prev)[:400], clean_text(nxt)[:400]


def _tagged(*parts: str, tag: str = "") -> str:
    return make_key(*parts, *([tag] if tag else []))


def _gloss_key(term: str, sentence: str, sig: str = "", tag: str = "") -> str:
    return _tagged(PV, "gloss", norm_key(term), norm_key(sentence), sig, tag=tag)


def _deep_key(term: str, sentence: str, sig: str = "", tag: str = "") -> str:
    return _tagged(PV, "deep", norm_key(term), norm_key(sentence), sig, tag=tag)


def _tr_key(text: str, sig: str = "", tag: str = "") -> str:
    return _tagged(PV, "tr", " ".join(text.split()), sig, tag=tag)


def _passage_notes(book: str, text: str) -> list[NoteHit]:
    return BOOKS.for_passage(book, text) if book else []


def _sse(gen, request: Request):
    """Server-sent events. On client disconnect Starlette cancels this generator; the
    LLM layer's finally-block then detaches the listener (and cancels orphaned jobs)."""
    async def body():
        try:
            async for ev, data in gen:
                payload = {"t": data} if ev == "token" else (data if isinstance(data, dict) else {"message": data})
                yield f"event: {ev}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        finally:
            try:
                await gen.aclose()
            except BaseException:  # already closed / cancelled
                pass
    return StreamingResponse(body(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


def _selected_provider(st) -> ol.Provider | None:
    m = ol.MODELS.get(st.settings.model)
    return st.online.providers[m.provider] if m else None


def _maybe_probe(st) -> None:
    """Look up keys added since the last visit (Keychain, in a thread) so the model menu offers them;
    in online mode, re-check the selected model's provider in the background when its status is stale
    (free call): the first click then knows whether to go online, and the TLS connection is open."""
    asyncio.create_task(asyncio.to_thread(st.online.refresh_keys))
    p = _selected_provider(st)
    if st.settings.engine != "online" or not p or not p.keys.cached:
        return
    now = time.time()
    if now - max(p.health.ok_at, p.health.fail_at, p.probe_started) > ONLINE_PROBE_EVERY_S:
        p.probe_started = now
        asyncio.create_task(p.check())


# ----------------------------------------------------------------------------- pages

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    st = request.app.state
    llm: LLM = st.llm
    await asyncio.to_thread(st.online.refresh_keys)
    info = {"mlx_lm.server": MLX_URL + (" (up)" if await llm.healthy() else " (DOWN)"),
            "local model": MLX_MODEL + (f" + LoRA {MLX_ADAPTER}" if MLX_ADAPTER else ""),
            "oxford private API": oxford.dcs.PRIVATE_API,
            "slang entries": GLOSSARY.size, "book glossaries": {k: len(v) for k, v in BOOKS.books.items()},
            "cache": st.store.counts(), "llm stats": llm.snapshot()["stats"]}
    return pages.status_page(info, _settings_payload(st))


@app.get("/lookup", response_class=HTMLResponse)
async def lookup(request: Request, term: str = "", sentence: str = "", prev: str = "",
                 next: str = "", book: str = "", page: str = "", theme: str = "",
                 src: str = Query("", alias="from")):
    t0 = time.perf_counter()
    term, sentence, prev, nxt = _ctx(term, sentence, prev, next)
    store: Store = request.app.state.store
    if term and _is_passage(term):
        notes = _passage_notes(book, term)
        params = {"text": term, "prev": prev, "book": book, "theme": theme}
        sig = ",".join(h.note.id for h in notes)
        p = plan(request, "translate", lambda tag: _tr_key(term, sig, tag))
        resp = HTMLResponse(pages.translate_page(term, params, store.get("translate", p.key), notes,
                                                 engine=engine_info(request, p)))
        resp.headers["Server-Timing"] = f"total;dur={(time.perf_counter() - t0) * 1000:.1f}"
        return resp

    t1 = time.perf_counter()
    ev = evidence(term, sentence, book)
    t2 = time.perf_counter()
    ox_html = oxford.render_html(ev.lk)
    t3 = time.perf_counter()
    p = plan(request, "gloss", lambda tag: _gloss_key(term, sentence, ev.sig, tag))
    cached = store.get("gloss", p.key) if term else None
    params = {"term": term, "sentence": sentence, "prev": prev, "next": nxt, "book": book, "page": page,
              "theme": theme}
    timings = {"oxford": (t2 - t1) * 1000, "render": (t3 - t2) * 1000}
    html = pages.card(ev.lk, params, ev.slang, cached, stream_gloss=bool(term) and src != "xref",
                      timings=timings, oxford_html=ox_html, notes=ev.notes, name=ev.name,
                      engine=engine_info(request, p))
    total = (time.perf_counter() - t0) * 1000
    resp = HTMLResponse(html)
    resp.headers["Server-Timing"] = (f"oxford;dur={timings['oxford']:.1f}, render;dur={timings['render']:.1f}, "
                                     f"total;dur={total:.1f}")
    resp.headers["X-Bridge-Gloss"] = "cached" if cached else "stream"
    return resp


@app.get("/translate", response_class=HTMLResponse)
async def translate(request: Request, text: str = "", prev: str = "", book: str = "", page: str = "",
                    theme: str = ""):
    text = clean_text(text)[:6000]
    store: Store = request.app.state.store
    notes = _passage_notes(book, text)
    sig = ",".join(h.note.id for h in notes)
    params = {"text": text, "prev": clean_text(prev)[:400], "book": book, "theme": theme}
    p = plan(request, "translate", lambda tag: _tr_key(text, sig, tag))
    return pages.translate_page(text, params, store.get("translate", p.key) if text else None, notes,
                                engine=engine_info(request, p))


# ----------------------------------------------------------------------------- streams

@app.get("/api/gloss")
async def api_gloss(request: Request, term: str = "", sentence: str = "", prev: str = "", next: str = "",
                    book: str = ""):
    term, sentence, prev, nxt = _ctx(term, sentence, prev, next)
    ev = evidence(term, sentence, book)
    msgs = prompts.gloss_messages(term, sentence, prev=prev, nxt=nxt, **ev.prompt_kw())
    two_lines = oxford.wants_note(ev.lk, bool(ev.slang) or bool(ev.notes))
    p = plan(request, "gloss", lambda tag: _gloss_key(term, sentence, ev.sig, tag))
    gen = request.app.state.llm.stream("gloss", p.key, msgs, max_tokens=64 if two_lines else 20,
                                       temperature=0.1, cancel_when_orphaned=False,
                                       stop=None if two_lines else ["\n"],
                                       route=p.route, fallback=p.fallback, note=p.note)
    return _sse(gen, request)


@app.get("/api/deep")
async def api_deep(request: Request, term: str = "", sentence: str = "", prev: str = "", next: str = "",
                   book: str = ""):
    term, sentence, prev, nxt = _ctx(term, sentence, prev, next)
    ev = evidence(term, sentence, book)
    msgs = prompts.deep_messages(term, sentence, prev=prev, nxt=nxt, book=book, **ev.prompt_kw())
    p = plan(request, "deep", lambda tag: _deep_key(term, sentence, ev.sig, tag))
    gen = request.app.state.llm.stream("deep", p.key, msgs, max_tokens=280, temperature=0.3,
                                       cancel_when_orphaned=True, route=p.route, fallback=p.fallback,
                                       note=p.note)
    return _sse(gen, request)


@app.get("/api/translate")
async def api_translate(request: Request, text: str = "", prev: str = "", book: str = ""):
    text = clean_text(text)[:6000]
    notes = _passage_notes(book, text)
    msgs = prompts.translate_messages(text, clean_text(prev)[:400], book, [h.prompt_line() for h in notes])
    max_tokens = min(1500, 48 + int(len(text.split()) * 2.6))
    sig = ",".join(h.note.id for h in notes)
    p = plan(request, "translate", lambda tag: _tr_key(text, sig, tag))
    gen = request.app.state.llm.stream("translate", p.key, msgs, max_tokens=max_tokens, temperature=0.2,
                                       cancel_when_orphaned=True, route=p.route, fallback=p.fallback,
                                       note=p.note)
    return _sse(gen, request)


# ----------------------------------------------------------------------------- settings / online

def _settings_payload(st) -> dict:
    paid = st.settings.google_paid
    prov = _selected_provider(st)
    return {"settings": st.settings.public(), "providers": st.online.status(),
            "online": prov.status() if prov else None,          # the selected model's provider
            "spend": st.store.spend_summary(),
            "models": {m.id: {"label": m.label, "short": m.short, "provider": m.provider, "tier": m.tier,
                              "version": m.version, "why": m.why, "price": ol.price_line(m.id, paid),
                              "thinking_optional": m.thinking_optional}
                       for m in ol.MODELS.values()},
            "efforts": list(ol.EFFORTS)}


@app.get("/api/settings")
async def get_settings(request: Request):
    return _settings_payload(request.app.state)


@app.post("/api/settings")
async def post_settings(request: Request):
    if not _origin_ok(request):
        return JSONResponse({"error": "forbidden origin"}, status_code=403)
    if not request.headers.get("content-type", "").startswith("application/json"):
        return JSONResponse({"error": "send JSON"}, status_code=415)
    try:
        patch = await request.json()
    except ValueError:
        return JSONResponse({"error": "invalid JSON"}, status_code=400)
    st = request.app.state
    before = (st.settings.engine, st.settings.model)
    st.settings.update(patch)
    st.online.google_paid = st.settings.google_paid
    p = _selected_provider(st)
    if st.settings.engine == "online" and before != (st.settings.engine, st.settings.model) and p and p.has_key:
        asyncio.create_task(p.check())      # know right away whether the new model's provider is reachable
    return _settings_payload(st)


@app.post("/api/online/check")
async def online_check(request: Request, provider: str = ""):
    """Free connection + key check of one provider (default: the selected online model's)."""
    if not _origin_ok(request):
        return JSONResponse({"error": "forbidden origin"}, status_code=403)
    st = request.app.state
    if provider not in ol.PROVIDERS:
        p = _selected_provider(st)
        provider = p.info.id if p else "deepseek"
    res = await st.online.check(provider)
    return {**res, "provider": provider, **_settings_payload(st)}


# ----------------------------------------------------------------------------- JSON / ops

@app.get("/api/lookup")
async def api_lookup(request: Request, term: str = "", sentence: str = "", book: str = ""):
    term, sentence, _, _ = _ctx(term, sentence, "", "")
    ev = evidence(term, sentence, book)
    p = plan(request, "gloss", lambda tag: _gloss_key(term, sentence, ev.sig, tag))
    return {"term": term, "method": ev.lk.method, "source": ev.lk.source, "resolved": ev.lk.resolved,
            "oxford_ms": round(ev.lk.ms, 2), "digest": ev.digest,
            "wants_note": oxford.wants_note(ev.lk, bool(ev.slang) or bool(ev.notes)),
            "form": ev.form, "name": ev.name, "hints": list(ev.hints), "slang": [h.__dict__ for h in ev.slang],
            "book_notes": [{"lemma": h.note.lemma, "definition": h.note.definition, "here": h.here}
                           for h in ev.notes],
            "engine": p.route.label, "gloss_cached": request.app.state.store.get("gloss", p.key)}


@app.post("/api/keepwarm")
async def keepwarm(request: Request):
    """The reading page calls this on open/focus and every few minutes while visible, so the
    model is paged back in (after hours idle macOS swaps it out: first click took ~7 s)."""
    st = request.app.state
    _maybe_probe(st)
    now = time.time()
    if now - st.last_warm < KEEPWARM_EVERY_S:
        return {"warm": "recent"}
    st.last_warm = now
    asyncio.create_task(st.llm.ping(prompts.GLOSS_SYSTEM))
    return {"warm": "started"}


@app.get("/health")
async def health(request: Request):
    st = request.app.state
    llm: LLM = st.llm
    return {"ok": True, "mlx": await llm.healthy(), "oxford": oxford.dcs.PRIVATE_API,
            "oxford_warmup_ms": round(st.oxford_warmup_ms, 1), "engine": st.settings.engine,
            "model": st.settings.model if st.settings.engine == "online" else "local",
            "online": (st.online.unavailable_reason(st.settings.model) or "available")
            if st.settings.engine == "online" else None,
            "book_glossaries": sorted(BOOKS.books), "uptime_s": round(time.time() - st.started)}


@app.get("/stats")
async def stats(request: Request):
    st = request.app.state
    return {**st.llm.snapshot(), "cache": st.store.counts(), "engine": st.settings.engine,
            "spend": st.store.spend_summary()}


_WARM_SENTENCE = "Doña Chuy sacó un sobre del cajón y se lo dio a Mariana antes de que se fuera."


@app.post("/api/warmup")
async def warmup(request: Request):
    st = request.app.state
    ev = evidence("sobre", _WARM_SENTENCE)
    convs = [
        prompts.gloss_messages("sobre", _WARM_SENTENCE, **ev.prompt_kw()),
        prompts.translate_messages(_WARM_SENTENCE + " " + _WARM_SENTENCE),
        prompts.deep_messages("sobre", _WARM_SENTENCE, **ev.prompt_kw()),
    ]
    st.last_warm = time.time()
    p = _selected_provider(st)
    probe = p.check() if st.settings.engine == "online" and p else None
    results = await asyncio.gather(st.llm.warmup(convs), *([probe] if probe else []))
    out = {"warmup": results[0], "engine": st.settings.engine}
    if probe:
        out["online"] = {k: v for k, v in results[1].items() if k in ("ok", "reason", "ms", "balance")}
    return out


@app.post("/api/cache/clear")
async def cache_clear(request: Request, kind: str = "", term: str = "", sentence: str = "", book: str = ""):
    """Drop one cached result (e.g. to regenerate a bad gloss): with and without book notes, for the
    local engine and for every reasoning effort of the selected online model (DeepSeek, Google or
    OpenRouter)."""
    st = request.app.state
    store: Store = st.store
    key = {"gloss": _gloss_key, "deep": _deep_key}.get(kind)
    if not key:
        return JSONResponse({"error": "kind must be gloss or deep"}, status_code=400)
    t, s, _, _ = _ctx(term, sentence, "", "")
    m = ol.MODELS.get(st.settings.model)
    tags = {"", st.llm.local.tag} | ({Route(m.provider, m.id, e).tag for e in ol.EFFORTS} if m else set())
    for sig in {"", evidence(t, s, book).sig if book else ""}:
        for tag in tags:
            store.delete(kind, key(t, s, sig, tag))
    return {"deleted": True}


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)
