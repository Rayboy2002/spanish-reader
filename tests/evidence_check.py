#!/usr/bin/env python
"""Quick checks of the evidence layer: no model, no network, ~2 s.

  .venv/bin/python tests/evidence_check.py
  .venv/bin/python tests/evidence_check.py --idiom "colgar los tenis"     # what is already known about an idiom

Covers the phrase that started it (el dedo del corazón = middle finger, however it is selected or typed), the
expression finder and its known misfires, the answer checker, the numbered-choice stream, pronoun hints, and the web
dictionaries' failure paths (offline, rate limit, changed page, slow site, switched off) against a fake server.
"""
from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge import evidence as evd  # noqa: E402
from bridge import grammar, oxford, phrases, pronouns, verify, web  # noqa: E402
from bridge.store import Store  # noqa: E402
from bridge.wiktionary import WIKTIONARY  # noqa: E402

failed = 0


def check(name: str, ok: bool, got="") -> None:
    global failed
    failed += not ok
    print(f"  {'✓' if ok else '✗'} {name}" + ("" if ok else f"   got: {got!r}"))


def meaning(term: str, sentence: str) -> str:
    return " | ".join(o.text for o in evd.gather(term, sentence).options)


def lookups() -> None:
    print("Lookups")
    s = "Ahí cabía el dedo del corazón."
    for term, sent in (("el dedo del corazón", s), ("dedo del corazón", s), ("dedo", s), ("el dedo de corazon", ""),
                       ("los dedos del corazón", "")):
        check(f"{term} = middle finger", "middle finger" in meaning(term, sent), meaning(term, sent))
    check("corazón alone stays 'heart'", "heart" in meaning("corazón", "Me duele el corazón."))
    check("hijas finds hijo, -a", "daughter" in meaning("hijas", "Tiene dos hijas."), meaning("hijas", "Tiene dos hijas."))
    check("gatas offers the Mexican sense (maid)", "maid" in meaning("gatas", "Eso les gusta a las gatas."))
    check("harto: its own entry before hartar", oxford.lookup("harto").entries[0].headword == "harto")
    check("explanation-only senses count", "Indigenous" in meaning("encomenderos", "los encomenderos de la colonia"))


def expressions() -> None:
    print("Expressions" + ("" if WIKTIONARY.available else "  (Wiktionary index missing: run tools/build_web_glossary.py)"))
    yes = (("Todo el tiempo le echaban en cara el dinero.", "cara", "echarle algo en cara"), ("Llegó oliendo a rayos.", "rayos", "oler a rayos"),
           ("Lo dijo en sus cinco sentidos.", "sentidos", "cinco sentidos"), ("Lo envolvió en papel de China.", "papel", "papel de China"))
    for sent, word, want in yes:
        hits = [h.phrase for h in phrases.find(sent, word)]
        check(f"{word}: {want}", any(want in h for h in hits), hits)
    for sent, word, want in (("Nos íbamos de pinta.", "pinta", "irse de pinta"), ("Ponte las pilas.", "pilas", "ponerse las pilas"),
                             ("Se dio cuenta tarde.", "cuenta", "darse cuenta"), ("No te hagas bolas.", "bolas", "hacerse bolas"),
                             ("Está en la lona.", "lona", "estar en la lona")):
        hits = [h.phrase for h in phrases.find(sent, word)]
        check(f"{sent} {want}", want in hits, hits)
    no = (("Hacía bolas con el papel.", "bolas", "hacerse bolas"), ("Le daba color a la casa.", "color", "darse color"),
          ("Mañana vas a dar tu clase.", "dar", "ir a dar a"), ("Eso fue lo último del menú.", "último", "ser lo último"),
          ("Fuimos a ver a Lupita.", "ver", "a ver"), ("Rentaron un camión para llevarnos al cine.", "llevarnos", "para llevar"),
          ("Con el paso del tiempo olvidó.", "paso", "pasar tiempo"), ("La sala estaba a media luz.", "media", "a medias"),
          ("Hacen ejercicio los sábados.", "sábados", "hacer sábado"), ("Lupe se juntó con sus primas.", "juntó", "junto con"),
          ("Dicen que era una mala mujer.", "mala", "mala mujer"))
    for sent, word, bad in no:
        hits = [h.phrase for h in phrases.find(sent, word)]
        check(f"{word}: not {bad}", bad not in hits, hits)


def mexican_list() -> None:
    print("Mexican idioms and rules")
    first = lambda term, sent: (evd.gather(term, sent).options or [evd.Option("", "", "")])[0].text
    for term, sent, want in (("ansias", "No comas ansias, ya mero llega.", "to be impatient"),
                             ("volteó a verme", "Ella volteó a verme sin decir nada.", "to turn and look at"),
                             ("está más buena", "De veras está más buena que la otra.", "to be hot"),
                             ("ceja", "Se asomó por la ceja del cerro.", "crest (of a hill)"),
                             ("Te vaciaste", "¡Te vaciaste, mano!", "you outdid yourself")):
        check(f"{term}: {want}", want in first(term, sent), first(term, sent))
    check("ceja: eyebrow", "eyebrow" in first("ceja", "Levantó una ceja."), first("ceja", "Levantó una ceja."))
    check("salió a su abuela: takes after", any("take after" in h for h in evd.gather("salió a su abuela", "Lupita salió a su abuela.").hints))


def translations() -> None:
    print("Hints for translations")
    pe = evd.passage("Mi tía se enfermó después de alumbrarlo. Era una mujer divorciada.")
    check("hard word: alumbrarlo, not divorciada", [h[0] for h in pe.hard] == ["alumbrarlo"], pe.hard)
    pe = evd.passage("Rentaban un cuarto en esa vecindad del centro.")
    check("vecindad: tenement house", pe.words == [("vecindad", "tenement house (in Mexico; elsewhere neighborhood)")], pe.words)
    check("canelas and ceja: from our glossary", [evd.passage(x).words[:1] for x in ("Sirvieron las canelas bien calientes.", "Subió a la ceja del cerro.")]
          == [[("canelas", "hot cinnamon tea, usually laced with alcohol")], [("ceja", "brow, crest (of a hill); strip of woodland")]])
    for tr, meaning, want in (("The mother died when he lit the lamp and gave him a look.", "gave birth to", False), ("She died giving birth to him.", "gave birth to", True),
                              ("The link is explicit.", "clear, explicit", True), ("He took his machete.", "machete", True)):
        check(f"{tr[:30]!r} says {meaning!r}: {want}", verify.mentions(tr, meaning) is want)
    check("English words are left alone", not evd.passage("My brother should always wash the dishes.").hard)
    check("le = my grandmother", "her" in "".join(pronouns.notes("Mi abuela llamó temprano. Entonces le conté todo.")))
    check("Al maestro le dije: said right there", not pronouns.notes("Al maestro le dije la verdad.", "Ella salió."))


async def corrections() -> None:
    """spanish_bridge._translation with a scripted model: replaced when a hard word was missed, left alone otherwise."""
    print("Translation corrected by its hard words (scripted model)")
    import spanish_bridge as sb
    right, wrong, asked = "My aunt got sick after giving birth to him.", "My aunt got sick after lighting it up.", []

    async def model(kind, key, messages, **kw):
        asked.append(kind)
        q = messages[1]["content"]
        if kind == "choice":
            n = next(ln.split(".")[0] for ln in q.splitlines() if "give birth" in ln and ln[0].isdigit())
            yield "token", f"#{n} gave birth to"
        else:
            yield "token", right if "WORDS:" in q or first == right else wrong
        yield "done", {"ttft_ms": 1, "total_ms": 2}

    text = "Mi tía se enfermó después de alumbrarlo."
    for first, want in ((wrong, ["token", "done", "status", "status", "reset", "token", "done"]), (right, ["token", "done", "status", "status"])):
        with tempfile.TemporaryDirectory() as tmp:
            local = SimpleNamespace(online=False, tag="", label="fake")
            st = SimpleNamespace(llm=SimpleNamespace(stream=model, local=local), store=Store(f"{tmp}/t.sqlite"), web=None)
            events = [e async for e in sb._translation(SimpleNamespace(app=SimpleNamespace(state=st)), sb.Plan(local, "k", None, ""),
                                                       text, "", "", evd.passage(text))]
            check(f"first version {'missed it' if first == wrong else 'was right'}: {'replaced' if first == wrong else 'kept'}",
                  [k for k, _ in events] == want and st.store.get("translate", "k") == right, events)
    check("one word at a time, after the translation", asked[:3] == ["draft", "choice", "draft"], asked)


def idiom(text: str) -> None:
    """Is an idiom already explained? (before adding it to bridge/data/mx_idioms.json)"""
    for t in phrases.tokenize(text):
        if t.fold not in phrases.FUNCTION:
            for h in phrases.find(text + ".", t.raw):
                print(f"  {t.raw}: {h.prompt_line()} ({h.source})")


def checker() -> None:
    print("Answer check")
    M = verify.Meaning
    hut = [M("Oxford", "hut, small house")]
    finger = [M("Oxford", "middle finger", True, frozenset(verify.words("finger; toe; heart")))]
    for text, ms, want in (("jackals", hut, "conflict"), ("huts", hut, "ok"), ("The heart finger", finger, "conflict"),
                           ("middle finger", finger, "ok"), ("They threw it in our faces", [M("Oxford", "to throw something back in somebody's face")], "ok"),
                           ("a guess", [], "none")):
        got = verify.check(text, ms).status
        check(f"{text!r} -> {want}", got == want, got)
    check("Mexican hasta: 'until then I knew' is rejected", not grammar.HASTA.accepts("until then I knew"))
    check("Mexican hasta: 'only then did I know' is accepted", grammar.HASTA.accepts("only then did I know"))
    check("'#6 cacti' -> 6", evd.split_choice("#6 cacti") == (6, "cacti"), evd.split_choice("#6 cacti"))
    check("'10 pesos' is not a choice", evd.split_choice("10 pesos")[0] is None)

    async def stream():
        async def gen():
            for t in ("#", "1", "2", " ", "organ", "-pipe cacti"):
                yield "token", t
            yield "done", {}
        return [x async for x in evd.without_choice(gen())]
    got = asyncio.run(stream())
    check("the number never reaches the reader", got[0] == ("choice", 12) and "".join(d for k, d in got if k == "token") == "organ-pipe cacti", got)
    text = "Mi madre lo sabía. Yo le prometí volver."
    check("le = mi madre (her)", "her" in " ".join(pronouns.notes(text)), pronouns.notes(text))
    check("le with usted is left alone", not pronouns.notes("Mi madre lo sabía. A usted le digo la verdad."))


# the markup of a Diccionario de americanismos entry, with an invented word
PAGE = ('<div id="resultados"><entry><table><tr><td class="da2"><span class="da8">fulanejo, -a.</span></td></tr>'
        '<tr><td> </td><td>I.</td><td>1.</td><td>adj. <i>Mx</i>, <i>Gu.</i> Referido a persona, que canta mal. pop ^ desp.</td></tr>'
        '<tr><td> </td><td>2.</td><td><i>Ar.</i> Otra cosa.</td></tr></table></entry></div>')


async def web_paths() -> None:
    print("Web dictionaries (fake server)")
    s = "Era un fulanejo."

    def make(handler, on=True):
        w = web.Web(Store(tempfile.mktemp(suffix=".sqlite")), lambda: on)
        w._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        w.sources["asale"].every_s = 0.02
        return w

    w = make(lambda r: httpx.Response(200, text=PAGE))
    ev, new = await evd.gather_web("fulanejo", s, "", w)
    check("a new word is fetched and used", new and "canta mal" in " ".join(o.text for o in ev.options), [o.text for o in ev.options])
    check("only its Mexican sense, with the flag", [x["flags"] for _, x in ev.regional] == [["derogatory"]], ev.regional)
    n = w.requests
    await evd.gather_web("fulanejo", s, "", w)
    check("asked only once", w.requests == n, w.requests)
    seen = []
    w = make(lambda r: seen.append(str(r.url)) or httpx.Response(200, text="Aviso: id=\"resultados\" no está"))
    await evd.gather_web("fulanejo", s, "Mi libro", w)
    check("only the word is sent", len(seen) == 1 and seen[0].endswith("/damer/fulanejo"), seen)
    check("'not found' is remembered", w.cached("asale", "fulanejo") == {}, w.cached("asale", "fulanejo"))

    def dead(r):
        raise httpx.ConnectError("offline")
    w = make(dead)
    ev, new = await evd.gather_web("arrimados", "Vivían arrimados a su tía.", "", w)
    check("offline: local evidence, source paused", not new and len(ev.options) > 1 and not w.sources["asale"].ready)
    w = make(lambda r: httpx.Response(429, headers={"retry-after": "77"}))
    await evd.gather_web("fulanejo", s, "", w)
    check("429: waits as long as asked", "77 s" in w.status()["sources"]["asale"]["state"], w.status())
    w = make(lambda r: httpx.Response(200, text="<html>redesigned</html>"))
    await evd.gather_web("fulanejo", s, "", w)
    check("changed page: nothing wrong is stored", w.cached("asale", "fulanejo") is None)
    w = make(dead, on=False)
    await evd.gather_web("fulanejo", s, "", w)
    check("switched off: no request", w.requests == 0 and w.prepare("asale", ["x"]) == 0)

    async def slow(r):
        await asyncio.sleep(3)
        return httpx.Response(200, text=PAGE)
    w = make(slow)
    t = time.perf_counter()
    await evd.gather_web("fulanejo", s, "", w)
    check("slow site: a click waits at most 1.2 s", time.perf_counter() - t < web.CLICK_WAIT_S + 0.2, time.perf_counter() - t)
    await w.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--idiom"]:
        sys.exit(idiom(" ".join(sys.argv[2:])))
    if not WIKTIONARY.available:
        sys.exit("The expression index is missing. Build it first: .venv/bin/python tools/build_web_glossary.py")
    lookups()
    expressions()
    mexican_list()
    translations()
    asyncio.run(corrections())
    checker()
    asyncio.run(web_paths())
    print(f"\n{'all passed' if not failed else f'{failed} FAILED'}")
    sys.exit(bool(failed))
