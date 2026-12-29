"""Server-rendered HTML for the lookup card, the translation pane, the writing page and the settings.

The Oxford entry (and any cached gloss) is in the first response, so it paints
immediately; card.js then streams whatever is not cached yet.
"""
from __future__ import annotations

import html
import re
from urllib.parse import quote, urlencode

from . import web
from .evidence import Evidence, PassageEvidence, split_choice
from .slang import SlangHit

_STATIC_VER = "10"


def _e(s: str) -> str:
    return html.escape(s or "", quote=True)


def gloss_html(text: str) -> str:
    """Line 1 = meaning (bold), lines starting with · = notes."""
    lines = [ln.strip() for ln in (text or "").replace("**", "").splitlines() if ln.strip()]
    if not lines:
        return ""
    out = [f'<div class="meaning">{_e(lines[0])}</div>']
    for ln in lines[1:]:
        out.append(f'<div class="note">{_e(ln.lstrip("·•-* ").strip())}</div>')
    return "".join(out)


def _head(title: str) -> str:
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{_e(title)}</title>'
            f'<link rel="stylesheet" href="/static/card.css?v={_STATIC_VER}"></head>')


def _body(kind: str, params: dict) -> str:
    theme = params.get("theme", "")
    cls = f"card {kind} theme-{theme}" if theme in ("dark", "light") else f"card {kind}"
    return f'<body class="{cls.strip()}">'


def _slang_html(hits: list[SlangHit]) -> str:
    if not hits:
        return ""
    items = []
    for h in hits:
        reg = (f' <span class="reg reg-{_e(h.reg)}">{_e(h.reg)}</span>'
               if h.reg in ("vulgar", "derogatory", "rural") else "")
        note = f' <span class="snote">{_e(h.note)}</span>' if h.note else ""
        items.append(f'<li><b>{_e(h.key)}</b> — {_e(h.en)}{reg}{note}</li>')
    return f'<section class="slang"><div class="label">Mexican usage</div><ul>{"".join(items)}</ul></section>'


def _notes_html(notes, book: str) -> str:
    if not notes:
        return ""
    items = "".join(
        f'<li><b>{_e(h.note.lemma)}</b> — {_e(h.note.definition)}'
        f'{"" if h.here else " <span class=snote>(note on another passage of this word)</span>"}</li>'
        for h in notes)
    title = f"Editor's note · {_e(book)}" if book else "Editor's note"
    return f'<section class="booknote"><div class="label">{title}</div><ul>{items}</ul></section>'


def _expressions_html(hits, part: bool) -> str:
    """The fixed expression the click belongs to: the first thing to read when there is one."""
    if not hits:
        return ""
    items = "".join(
        f'<li><b>{_e(h.found)}</b>'
        f'{f" <span class=snote>({_e(h.phrase)})</span>" if h.phrase.lower() != h.found.lower() else ""}'
        f' — {_e(h.en)} <span class="snote">{_e(h.labels + " · " if h.labels else "")}{_e(h.source)}</span></li>' for h in hits)
    return (f'<section class="expr"><div class="label">{"Part of an expression" if part else "Expression"}</div>'
            f'<ul>{items}</ul></section>')


def _regional_html(ev: Evidence) -> str:
    out = ""
    if ev.regional:
        items = "".join(f'<li><b>{_e(w)}</b> — {_e(web.sense_line(s))}</li>' for w, s in ev.regional)
        href = "https://www.asale.org/damer/" + quote(ev.regional[0][0])
        out += (f'<section class="regional"><div class="label"><a href="{_e(href)}" target="_blank" '
                f'rel="noopener noreferrer">Diccionario de americanismos ↗</a></div><ul lang="es">{items}</ul></section>')
    if ev.words:
        items = "".join(f'<li><b>{_e(w.word)}</b> — {_e(w.en)}'
                        f'{f" <span class=snote>{_e(w.labels[:60])}</span>" if w.labels else ""}</li>' for w in ev.words)
        out += f'<section class="regional"><div class="label">Wiktionary</div><ul>{items}</ul></section>'
    if ev.wiki:
        title = ev.wiki.split(":")[0]
        href = "https://es.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))
        out += (f'<section class="regional"><div class="label"><a href="{_e(href)}" target="_blank" '
                f'rel="noopener noreferrer">Wikipedia ↗</a></div><p lang="es">{_e(ev.wiki)}</p></section>')
    return out


def evidence_html(ev: Evidence, book: str) -> str:
    """Everything between the gloss and the Oxford entry (also sent on its own when web evidence arrives late)."""
    return (_expressions_html(ev.phrases, len(ev.lk.term.split()) == 1) + _notes_html(ev.notes, book) +
            _slang_html(ev.slang) + _regional_html(ev))


def support_html(support: dict | None) -> str:
    """Where the gloss is backed up; the same wording as supportChip() in card.js."""
    if not support or support["status"] == "name":
        return ""
    label = support["label"]
    text, cls, tip = {
        "ok": (f"✓ {label}", "ok", f"The meaning above agrees with {label}."),
        "note": (f"from {label}", "ok", f"Based on {label}."),
        "conflict": ("≠ dictionary: compare below", "warn", "Gemma's reading of the sentence differs from the dictionary entry below."),
        "none": ("AI guess: not in the dictionaries", "warn", "No dictionary has this; Gemma worked it out from the sentence."),
    }[support["status"]]
    return f'<span class="support {cls}" title="{_e(tip)}">{_e(text)}</span>'


def _links_html(ev: Evidence) -> str:
    """Dictionaries for the reader to open: they only serve people, not programs."""
    t = ev.regional[0][0] if ev.regional else (ev.lk.entries[0].headword if ev.lk.entries else ev.lk.term)
    if len(ev.lk.term.split()) > 1:
        t = ev.lk.term
    q = quote(t.strip().lower())
    sites = (("Español de México (DEM)", f"https://dem.colmex.mx/ver/{q}"), ("RAE", f"https://dle.rae.es/{q}"),
             ("Wiktionary", f"https://en.wiktionary.org/wiki/{quote(t.strip().replace(' ', '_'))}#Spanish"))
    return ('<p class="links">Look it up: ' + " · ".join(
        f'<a href="{_e(u)}" target="_blank" rel="noopener noreferrer">{_e(n)} ↗</a>' for n, u in sites) + "</p>")


def engine_chip(engine: dict | None) -> str:
    """Model menu showing which model answers: local Gemma or an online model (card.js saves a change
    and reloads). Dot: grey = local, green = online model answers, amber = online model selected but
    local Gemma answers (no key, offline, rate-limited, ...)."""
    if not engine:
        return ""
    via = ""
    if engine["setting"] == "online":
        who = f"{engine['model']} ({engine['provider']})"
        if engine["online"]:
            cls = "on"
            title = f"{who} answers; local Gemma takes over when it is unreachable."
        else:
            cls = "down"
            title = f"{who} is selected, but {engine['note']}: local Gemma answers."
            via = '<span class="via">→ Gemma</span>'
    else:
        cls = "off"
        title = ("Gemma on this Mac answers. Picking an online model sends what you look up (with its "
                 "sentence and the neighbouring ones) or write to that model's provider.")
    if engine.get("forced"):
        title += " (Fixed by BRIDGE_ENGINE.)"
    dis = " disabled" if engine.get("forced") else ""
    opts = "".join(
        f'<optgroup label="{_e(g["label"])}">' + "".join(
            f'<option value="{_e(o["value"])}"{" selected" if o["value"] == engine.get("selected") else ""}>'
            f'{_e(o["text"])}</option>' for o in g["options"]) + "</optgroup>"
        for g in engine.get("groups", []))
    return (f'<label id="engine" class="engine {cls}" title="{_e(title)}">'
            f'<select id="engine-sel" aria-label="AI model"{dis}>{opts}</select>{via}</label>')


def card(ev: Evidence, params: dict, cached_gloss: str | None, stream_gloss: bool, timings: dict,
         oxford_html: str, engine: dict | None = None) -> str:
    lk, name = ev.lk, ev.name
    q = urlencode({k: v for k, v in params.items() if v})
    term = lk.term
    lemma = ""
    if lk.resolved and lk.resolved.lower() != term.lower():
        lemma = f'<span class="lemma">→ {_e(lk.resolved)}</span>'
    src = {"oxford": "Oxford", "larousse": "Larousse", "macos": "macOS", "none": "no entry"}.get(lk.source, lk.source)
    badge = f'<span class="src" title="{_e(lk.method)}">{src} · {timings.get("oxford", 0):.0f} ms</span>'
    if name:
        lemma += '<span class="namebadge" title="Capitalized mid-sentence: probably a name">name</span>'

    chosen = ""
    if cached_gloss:
        n, text = split_choice(cached_gloss)
        chosen = ev.sense_id(n)
        gloss = (f'<section id="gloss" class="gloss done cached">{gloss_html(text)}'
                 f'{support_html(ev.verdict(text, n).public())}</section>')
        meta = '<span id="meta" class="meta">⚡ cached</span>'
    elif stream_gloss:
        gloss = (f'<section id="gloss" class="gloss pending" data-stream="/api/gloss?{_e(q)}">'
                 f'<div class="skeleton"></div></section>')
        meta = '<span id="meta" class="meta"></span>'
    else:
        gloss = '<section id="gloss" class="gloss idle"></section>'
        meta = '<span id="meta" class="meta"></span>'

    actions = (f'<div class="actions">'
               f'<button id="deep-btn" data-stream="/api/deep?{_e(q)}" type="button">Deep explain</button>'
               f'<button id="use-btn" type="button" title="Copy the gloss into LUTE\'s translation field">'
               f'+ Use as translation</button>{engine_chip(engine)}{meta}</div>')

    sentence = params.get("sentence") or ""
    sent_html = ""
    if sentence:
        pat = re.compile(re.escape(term), re.I) if term else None
        s = _e(sentence)
        if pat:
            s = pat.sub(lambda m: f"<mark>{m.group(0)}</mark>", s, count=1)
        sent_html = f'<div class="sentence">{s}</div>'

    oxford_body = oxford_html
    if not oxford_body:
        oxford_body = '<p class="empty">No Oxford entry.</p>'

    return (_head(term) + _body("lookup", params) +
            f'<header><span class="term">{_e(term)}</span>{lemma}{badge}</header>'
            f'{sent_html}{gloss}{actions}'
            '<section id="deep" class="deep" hidden></section>'
            f'<div id="evidence">{evidence_html(ev, params.get("book", ""))}</div>'
            f'<section class="oxford ox" data-sense="{_e(chosen)}"><div class="label">Oxford Spanish–English</div>{oxford_body}</section>'
            f'{_links_html(ev) if term else ""}'
            f'<script src="/static/card.js?v={_STATIC_VER}"></script></body></html>')


def translate_page(text: str, params: dict, cached: str | None, ev: PassageEvidence, engine: dict | None = None) -> str:
    q = urlencode({k: v for k, v in params.items() if v})
    if cached:
        body = f'<section id="translation" class="translation done cached">{_e(cached)}</section>'
        meta = '<span id="meta" class="meta">⚡ cached</span>'
    else:
        body = (f'<section id="translation" class="translation pending" data-stream="/api/translate?{_e(q)}">'
                f'<div class="skeleton"></div></section>')
        meta = '<span id="meta" class="meta"></span>'
    return (_head("Translation") + _body("translate", params) +
            f'<header><span class="term">Translation</span>{engine_chip(engine)}{meta}</header>'
            f'{body}'
            f'<details class="source" open><summary>Spanish</summary><p>{_e(text)}</p></details>'
            f'{_expressions_html(ev.phrases, False)}{_notes_html(ev.notes, params.get("book", ""))}'
            f'<script src="/static/card.js?v={_STATIC_VER}"></script></body></html>')


def write_page(params: dict, engine: dict | None = None) -> str:
    """Writing help: a Spanish draft + the intended meaning -> corrections and the Mexican way to say it."""
    choices = (("", "Same as I wrote"), ("tu", "tú · friend"), ("usted", "usted · respectful"))
    radios = "".join(f'<label><input type="radio" name="address" value="{v}"{"" if v else " checked"}>'
                     f'<span>{t}</span></label>' for v, t in choices)
    return (_head("Say it in Mexican Spanish") + _body("write", params) +
            '<header><span class="term">Say it in Mexican Spanish</span>'
            '<a class="src" href="/">Settings</a></header>'
            '<form id="write" autocomplete="off">'
            '<label class="label" for="draft">Your sentence in Spanish</label>'
            '<textarea id="draft" lang="es-MX" spellcheck="true" rows="2" maxlength="1200" autofocus '
            'placeholder="Quiero preguntar si…"></textarea>'
            '<label class="label" for="meaning">What you are trying to say, and to whom</label>'
            '<textarea id="meaning" lang="en" rows="2" maxlength="800" '
            'placeholder="In English. For example: I want to ask my teacher if…"></textarea>'
            f'<fieldset class="address"><legend class="label">Talk to them as</legend>{radios}</fieldset>'
            f'<div class="actions"><button id="go" class="primary" type="submit">Check it</button>'
            f'{engine_chip(engine)}<span id="meta" class="meta"></span></div>'
            '</form>'
            '<section id="review" class="review" aria-live="polite" hidden></section>'
            f'<script src="/static/card.js?v={_STATIC_VER}"></script>'
            f'<script src="/static/write.js?v={_STATIC_VER}"></script></body></html>')


def status_page(info: dict, sp: dict) -> str:
    """Settings (model, thinking per task, Google billing) + status of each online provider + bridge status."""
    st = sp["settings"]
    current = st["model"] if st["engine"] == "online" else "local"
    provs = sp["providers"]
    groups = ['<optgroup label="On this Mac"><option value="local"'
              f'{" selected" if current == "local" else ""}>Gemma 4 · on this Mac (default)</option></optgroup>']
    for pid, pv in provs.items():
        keyed = bool(pv.get("key"))
        opts = "".join(
            f'<option value="{_e(k)}"{" selected" if k == current else ""}'
            f'{"" if keyed or k == current else " disabled"}>{_e(m["short"])}</option>'
            for k, m in sp["models"].items() if m["provider"] == pid)
        groups.append(f'<optgroup label="{_e(pv["label"])}{"" if keyed else " (no key)"}">{opts}</optgroup>')
    dis = " disabled" if st.get("forced_engine") else ""
    effort_names = {"none": "off / lowest", "low": "low", "high": "high"}
    tasks = {"gloss": "Word gloss", "translate": "Translation (t / Shift+T)", "deep": "Deep explain",
             "compose": "Writing help"}
    effort_rows = "".join(
        f'<tr><th>{label}</th><td><select name="effort.{k}">' +
        "".join(f'<option value="{e}"{" selected" if st["effort"].get(k) == e else ""}>{effort_names.get(e, e)}'
                f'</option>' for e in sp["efforts"]) + '</select></td></tr>'
        for k, label in tasks.items())
    billing = st.get("google_billing", "free")
    forced = (f'<p class="snote">BRIDGE_ENGINE={_e(st["forced_engine"])} is set, so the engine is fixed.</p>'
              if st.get("forced_engine") else "")
    where = "".join(f'<li><b>{_e(pv["label"])}</b>: {_e(pv["where"])}</li>' for pv in provs.values())
    keyhelp = "".join(
        f'<li><b>{_e(pv["label"])}</b>: <code>{_e(pv["envs"][0])}</code> or '
        f'<code>security add-generic-password -U -a "$USER" -s {_e(pv["keychain_service"])} -w</code> '
        f'(<a href="{_e(pv["keys_url"])}" target="_blank" rel="noopener noreferrer">get a key</a>)</li>'
        for pv in provs.values())
    rows = "".join(f"<tr><th>{_e(str(k))}</th><td>{_e(str(v))}</td></tr>" for k, v in info.items())
    demo = "/lookup?" + urlencode({"term": "platícame", "sentence": "Platícame cómo te fue en el viaje."})
    return (_head("Spanish Bridge") + '<body class="card status">'
            '<header><span class="term">Spanish Bridge</span><span id="saved" class="meta"></span></header>'
            '<form id="settings" class="settings" autocomplete="off">'
            '<div class="label">AI model</div>'
            f'<select name="choice" id="choice"{dis}>{"".join(groups)}</select>'
            '<p id="model-info" class="snote"></p>' + forced +
            '<div class="label">Web dictionaries</div>'
            '<select name="web">'
            f'<option value="on"{" selected" if st.get("web") else ""}>On: look up rare words and names online</option>'
            f'<option value="off"{"" if st.get("web") else " selected"}>Off: nothing is looked up online</option></select>'
            '<p id="web-info" class="snote"></p>'
            '<p class="privacy">When a page opens, its rare words are looked up one by one in the '
            'Diccionario de americanismos (asale.org) and its public names in Spanish Wikipedia, and the answers are '
            'kept on this Mac. Only the single word or name is sent, never a sentence, the book or your identity. '
            'This works with every AI model above, Gemma included.</p>'
            '<p class="privacy">Gemma itself runs on this Mac: with web dictionaries off, nothing leaves the machine. An online model gets the '
            'clicked word, its sentence, the neighbouring sentences, the book title and the dictionary / '
            'glossary evidence, or what you type on the writing page, sent by the bridge to:</p>'
            f'<ul class="privacy">{where}</ul>'
            '<p class="privacy">If the online model cannot answer (no internet, no key, rate limit, no credit) '
            'local Gemma answers instead. The Oxford entry, the slang glossary and cached answers work offline.</p>'
            '<div class="label">Thinking (reasoning effort)</div>'
            f'<table class="efforts">{effort_rows}</table>'
            '<p class="snote">Off is fastest and cheapest. Gemini and Claude Sonnet cannot switch thinking off; '
            '"off / lowest" uses their lowest level. Thinking delays the first word by seconds.</p>'
            '<div class="label">Google API key billing</div>'
            '<select name="google_billing">'
            f'<option value="free"{" selected" if billing == "free" else ""}>Free tier (no billing on the key\'s project)</option>'
            f'<option value="paid"{" selected" if billing == "paid" else ""}>Paid tier (billing enabled)</option>'
            '</select> <span class="snote">only changes the cost shown; set automatically when a paid-only '
            'Gemini model answers</span>'
            '</form>'
            '<section class="online-status"><div class="label">Online providers</div>'
            '<div id="providers">…</div>'
            '<div id="spend" class="snote"></div>'
            '<p class="snote">API keys (environment variable, else the macOS Keychain item; the Terminal '
            'command asks for the key, so it stays out of your shell history):</p>'
            f'<ul class="snote">{keyhelp}</ul></section>'
            '<div class="label">Bridge</div>'
            f'<table>{rows}</table>'
            f'<p><a href="/write">Writing help</a> · <a href="{_e(demo)}">Try a lookup</a> · <a href="/stats">stats</a> · '
            '<a href="/api/settings">settings JSON</a></p>'
            f'<script src="/static/settings.js?v={_STATIC_VER}"></script></body></html>')
