"""Checks for the writing help (/write, bridge/compose.py).

  .venv/bin/python tests/compose_check.py           diff / explanation logic only (instant, no model)
  .venv/bin/python tests/compose_check.py --live    + learner sentences through the running bridge, with whatever
                                                    engine it uses (start it with BRIDGE_ENGINE=local for Gemma;
                                                    an online model costs about $0.0003-0.005 per sentence)
  --ids 0,3   subset     --workers N   parallel requests (default 4)     -v   print every answer
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bridge.compose import review, tone_hint          # noqa: E402

# (draft, meaning, address, regex the corrected sentence must match, regex no Spanish in the answer may match)
SENTENCES = [
    ("si estas abierto a la idea, puedes mandame tarea",
     "I want to ask my teacher if they could give me homework, if they're open to the idea", "",
     r"(?i)si estás.*(mandarme|me puedes (mandar|dar))", r"mandame|\bestas\b|te late"),
    ("Yo soy 25 años y me gusta mucho los perros", "I'm 25 and I really like dogs", "",
     r"tengo 25 años.*gustan", r"soy 25"),
    ("Estoy excitado para la clase de mañana", "I'm excited for tomorrow's class", "usted",
     r"emocionad|entusiasmad|ganas", r"excitad|, usted\b"),
    ("Vale, os llamo cuando llego a mi piso", "Ok, I'll call you guys when I get to my apartment", "",
     r"(?i)\b(les|los) (llam|marc|habl)", r"\bos\b|\bpiso\b"),
    ("No se como decir que estoy looking forward a la fiesta",
     "I don't know how to say that I'm looking forward to the party", "", r"No sé cómo", r"looking"),
    ("Te echo de menos, cuando vienes a visitar me", "I miss you, when are you coming to visit me", "tú",
     r"¿cuándo vienes a visitarme", r"visitar me"),
    ("¿Me puedes pasar la sal, por favor?", "can you pass me the salt please", "",
     r"^¿Me puedes pasar la sal, por favor\?$", r"\bos\b"),
    ("Hola profesor, yo quiero saber si es posible cambiar nuestro clase a jueves porque yo tengo una cita con "
     "el doctor en miercoles. Gracias por entender",
     "asking my teacher to move our class to Thursday because I have a doctor's appointment on Wednesday", "usted",
     r"nuestra clase.*el miércoles", r"nuestro clase|en miércoles"),
    ("Quiero que tu vienes a mi fiesta", "I want you to come to my party", "tú", r"tú vengas|que vengas", r"vienes a mi"),
    ("Yo necesito ayuda con mi tarea por que no entiendo los verbos",
     "I need help with my homework because I don't understand the verbs", "", r"tarea porque no entiendo", r"\bpor que\b"),
    ("Cuanto cuesta este camisa", "asking the clerk in a store how much this shirt costs", "",
     r"(?i)¿?cuánto cuesta esta camisa", r"este camisa"),
    ("Lo siento, estoy tarde", "sorry, I'm running late", "", r"(?i)tarde", r"estoy tarde"),
    ("He sido aprendiendo español por dos años", "I've been learning Spanish for two years", "",
     r"(?i)he estado aprendiendo|llevo (dos años )?aprendiendo", r"(?i)he sido"),
    ("Esta bien si yo traigo mi perro a tu casa?", "asking my friend if I can bring my dog to their house", "",
     r"¿Está bien si (yo )?(traigo|llevo)( a)? mi perro", r"¿?\bEsta bien\b"),
]


def logic() -> None:
    def rows(draft, fixed, *fix_lines):
        return review(draft, "\n".join([f"FIXED: {fixed}", *(f"FIX: {f}" for f in fix_lines)]))

    r = rows("si estas abierto a la idea, puedes mandame tarea", "Si estás abierto a la idea, ¿puedes mandarme tarea?",
             "puedes → puedes | needs an accent.", "la → la | No change needed.",
             "mandame → mandarme | the pronoun attaches to the infinitive.")
    assert [(f["from"], f["to"]) for f in r["fixes"]] == [("estas", "estás"), ("mandame", "mandarme")], r["fixes"]
    assert "you are" in r["fixes"][0]["why"], "a change the model forgot still gets the accent explanation"
    assert "".join(p["t"] for p in r["diff"] if p["k"] == "del") == "estasmandame"
    assert not r["clean"]

    r = rows("Yo soy 25 años y me gusta los perros", "Yo tengo 25 años y me gustan los perros",
             "soy → tengo | use tener for age.", "los → | gustar takes a singular verb.")
    assert [(f["to"], bool(f["why"])) for f in r["fixes"]] == [("tengo", True), ("gustan", False)], r["fixes"]

    r = rows("para hacer lo", "para hacerlo", "lo → hacerlo | the pronoun attaches to the infinitive.")
    assert [(f["from"], f["to"]) for f in r["fixes"]] == [("hacer lo", "hacerlo")], r["fixes"]

    r = rows("puedes mandame tarea", "¿me puedes mandar tarea?", "puedes → puedes | needs an accent.")
    assert len(r["fixes"]) == 1 and r["fixes"][0]["to"] == "me puedes mandar" and "puedes mandarme" in r["fixes"][0]["why"], r["fixes"]
    r = rows("nuestro clase", "nuestra clase", "nuestra → nuestra | clase is feminine.")
    assert r["fixes"] == [{"from": "nuestro", "to": "nuestra", "why": "clase is feminine."}], r["fixes"]

    r = rows("Te echo de menos, cuando vienes", "Te extraño, ¿cuándo vienes?", "echo de menos → extraño | the Mexican verb.")
    assert [(f["from"], f["to"]) for f in r["fixes"]] == [("echo de menos", "extraño"), ("cuando", "cuándo")], r["fixes"]

    r = rows("enfermo desde lunes", "enfermo desde el lunes", "desde lunes → desde el lunes | days take el.")
    assert r["fixes"][0]["from"] == "desde lunes", r["fixes"]
    assert rows("enfermo desde lunes", "enfermo desde el lunes")["fixes"][0] == {"from": "", "to": "el", "why": ""}

    r = rows("nos vemos mañana", "¡Nos vemos mañana!", "nos → Nos | capital letter.")
    assert r["clean"] and not r["fixes"], "capitals and punctuation are not mistakes"
    assert rows("Tú casa", "Tu casa")["fixes"][0]["why"].startswith("tu = your"), "accent that should not be there"

    r = review("Nos vemos", "**FIXED:** Nos vemos.\n**NATURAL:** \"Nos vemos.\" | See you.\n"
                            "OTHER: [casual] Ahí nos vemos. | See you around.\nWHY: Fine as it")
    assert r["same"] and r["natural"]["es"] == "Nos vemos." and r["other"]["tone"] == "casual", r
    r = review("Nos vemos", "FIXED: Nos vemos.\nNATURAL: Nos vem", final=False)
    assert r["fixed"] and r["natural"] is None, "an incomplete line is not shown"
    assert review("hola", "I can't help with that.")["raw"]
    assert review("Te extraño", "FIXED: Te extraño.\nNATURAL: Te extraño. | a\nOTHER: Te extraño | a")["other"] is None

    assert "said to a teacher" in tone_hint("puedes mandame tarea", "I want to ask my teacher if they could give me homework")
    assert "said to a waiter" in tone_hint("la cuenta", "asking the waiter for the check", "usted")
    assert "said to a profesor" in tone_hint("Hola profesor, quiero saber", "")
    assert "le parece" in tone_hint("hola", "hello", "usted")
    assert "keeps the learner's tú" in tone_hint("si estas abierto, puedes mandame tarea", "I want to ask my teacher")
    assert "tú" not in tone_hint("¿Me puede dar tarea?", "I want to ask my teacher")
    for meaning in ("I have a doctor's appointment", "I want to ask my friend for help", "I'm going to the doctor", ""):
        assert not tone_hint("tengo cita con el doctor", meaning), meaning
    print("logic: ok")


def ask(url: str, draft: str, meaning: str, address: str) -> tuple[dict, dict, float]:
    body = json.dumps({"draft": draft, "meaning": meaning, "address": address}).encode()
    req = urllib.request.Request(url + "/api/compose", body, {"Content-Type": "application/json"})
    t0, first, last, meta = time.time(), 0.0, {}, {}
    with urllib.request.urlopen(req, timeout=180) as r:
        for block in r.read().decode().split("\n\n"):
            if m := re.match(r"event: (\w+)\ndata: (.*)", block):
                data = json.loads(m[2])
                if m[1] == "error":
                    raise RuntimeError(data)
                if m[1] == "review":
                    last = data
                else:
                    meta = data
    return last, meta, time.time() - t0


def live(url: str, ids: list[int], workers: int, verbose: bool) -> int:
    def one(i):
        return i, *ask(url, *SENTENCES[i][:3])

    bad, t0, cost = 0, time.time(), 0.0
    with ThreadPoolExecutor(workers) as ex:
        for i, r, meta, secs in ex.map(one, ids):
            draft, _, address, want, avoid = SENTENCES[i]
            spanish = [r["fixed"], *(o["es"] for o in (r["natural"], r["other"]) if o)]
            problems = ([] if re.search(want, r["fixed"]) else ["FIXED misses " + want]) + \
                       [f"has {m[0]!r}: {s}" for s in spanish if (m := re.search(avoid, s))] + \
                       ([] if r["natural"] and r["natural"]["en"] and r["why"] else ["incomplete answer"])
            bad += bool(problems)
            cost += meta.get("cost_usd", 0)
            print(f"{'✗' if problems else '✓'} [{i}] {draft}   ({meta.get('engine')}, first word "
                  f"{meta.get('ttft_ms', 0) / 1000:.1f} s, all {secs:.1f} s)")
            if verbose or problems:
                print(f"    corrected: {r['fixed']}")
                for f in r["fixes"]:
                    print(f"      {f['from'] or '+'} → {f['to'] or '(leave out)'}: {f['why'] or '-'}")
                for name in ("natural", "other"):
                    if o := r[name]:
                        print(f"    {name}: {'[' + o['tone'] + '] ' if o['tone'] else ''}{o['es']}  =  {o['en']}")
                print(f"    why: {r['why']}")
            for p in problems:
                print("    PROBLEM:", p)
    print(f"live: {len(ids) - bad}/{len(ids)} ok in {time.time() - t0:.0f} s" + (f", ${cost:.4f}" if cost else ""))
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--ids", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    logic()
    if a.live:
        ids = [int(x) for x in a.ids.split(",")] if a.ids else list(range(len(SENTENCES)))
        sys.exit(1 if live(a.url, ids, a.workers, a.verbose) else 0)
