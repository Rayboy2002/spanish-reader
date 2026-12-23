"""Server-rendered HTML for the lookup card and the translation pane.

The Oxford entry (and any cached gloss) is in the first response, so it paints
immediately; card.js then streams whatever is not cached yet.
"""
from __future__ import annotations

import html
import re
from urllib.parse import urlencode

from .oxford import Lookup
from .slang import SlangHit

_STATIC_VER = "5"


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
        title = ("Gemma on this Mac answers (offline). Picking an online model sends the word, its sentence "
                 "and the neighbouring sentences to that model's provider.")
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


def card(lk: Lookup, params: dict, slang: list[SlangHit], cached_gloss: str | None,
         stream_gloss: bool, timings: dict, oxford_html: str, notes=(), name: bool = False,
         engine: dict | None = None) -> str:
    q = urlencode({k: v for k, v in params.items() if v})
    term = lk.term
    lemma = ""
    if lk.resolved and lk.resolved.lower() != term.lower():
        lemma = f'<span class="lemma">→ {_e(lk.resolved)}</span>'
    src = {"oxford": "Oxford", "larousse": "Larousse", "macos": "macOS", "none": "no entry"}.get(lk.source, lk.source)
    badge = f'<span class="src" title="{_e(lk.method)}">{src} · {timings.get("oxford", 0):.0f} ms</span>'
    if name:
        lemma += '<span class="namebadge" title="Capitalized mid-sentence: probably a name">name</span>'

    if cached_gloss:
        gloss = f'<section id="gloss" class="gloss done cached">{gloss_html(cached_gloss)}</section>'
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
        oxford_body = '<p class="empty">No Oxford entry. The explanation above comes from the model and the slang glossary.</p>'

    return (_head(term) + _body("lookup", params) +
            f'<header><span class="term">{_e(term)}</span>{lemma}{badge}</header>'
            f'{sent_html}{gloss}{actions}'
            '<section id="deep" class="deep" hidden></section>'
            f'{_notes_html(notes, params.get("book", ""))}'
            f'{_slang_html(slang)}'
            f'<section class="oxford ox"><div class="label">Oxford Spanish–English</div>{oxford_body}</section>'
            f'<script src="/static/card.js?v={_STATIC_VER}"></script></body></html>')


def translate_page(text: str, params: dict, cached: str | None, notes=(), engine: dict | None = None) -> str:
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
            f'{_notes_html(notes, params.get("book", ""))}'
            f'<script src="/static/card.js?v={_STATIC_VER}"></script></body></html>')


def status_page(info: dict, sp: dict) -> str:
    """Settings (model, thinking per task, Google billing) + status of each online provider + bridge status."""
    st = sp["settings"]
    current = st["model"] if st["engine"] == "online" else "local"
    provs = sp["providers"]
    groups = ['<optgroup label="On this Mac"><option value="local"'
              f'{" selected" if current == "local" else ""}>Gemma 4 · local (offline, default)</option></optgroup>']
    for pid, pv in provs.items():
        keyed = bool(pv.get("key"))
        opts = "".join(
            f'<option value="{_e(k)}"{" selected" if k == current else ""}'
            f'{"" if keyed or k == current else " disabled"}>{_e(m["short"])}</option>'
            for k, m in sp["models"].items() if m["provider"] == pid)
        groups.append(f'<optgroup label="{_e(pv["label"])}{"" if keyed else " (no key)"}">{opts}</optgroup>')
    dis = " disabled" if st.get("forced_engine") else ""
    effort_names = {"none": "off / lowest", "low": "low", "high": "high"}
    tasks = {"gloss": "Word gloss", "translate": "Translation (t / Shift+T)", "deep": "Deep explain"}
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
            '<p class="privacy">Gemma runs on this Mac: nothing leaves the machine. An online model gets the '
            'clicked word, its sentence, the neighbouring sentences, the book title and the dictionary / '
            'glossary evidence, sent by the bridge to:</p>'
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
            f'<p><a href="{_e(demo)}">Try a lookup</a> · <a href="/stats">stats</a> · '
            '<a href="/api/settings">settings JSON</a></p>'
            f'<script src="/static/settings.js?v={_STATIC_VER}"></script></body></html>')
