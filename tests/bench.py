#!/usr/bin/env python
"""Benchmark + verification for the offline Mexican-Spanish reader.

  .venv/bin/python tests/bench.py                 # against an already running stack
  .venv/bin/python tests/bench.py --full          # start ./start.sh, test, Ctrl+C it, verify cleanup
  .venv/bin/python tests/bench.py --full --sandbox  # same, with non-loopback network denied by the kernel

Covers: offline (socket audit + optional sandbox), Oxford/card latency, cold vs cached
gloss latency, KV prefix reuse, in-flight dedup, orphan cancellation, words / phrases /
enclitics / slang, streaming passage translation, LUTE injection, memory, clean shutdown.
Writes tests/RESULTS.md and tests/results.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import quote

import httpx

ROOT = Path(__file__).resolve().parents[1]
BRIDGE, LUTE, MLX = "http://127.0.0.1:8765", "http://127.0.0.1:5001", "http://127.0.0.1:8080"
PORTS = {"mlx": 8080, "bridge": 8765, "lute": 5001}
SANDBOX = ('(version 1)(allow default)(deny network-outbound)'
           '(allow network-outbound (remote ip "localhost:*"))(allow network-outbound (remote unix-socket))')

CASES = [  # category, term, sentence (realistic book sentences)
    ("regular", "ventana", "Mariana abrió la ventana para que entrara el aire fresco de la mañana."),
    ("regular", "cajón", "Doña Chuy sacó un sobre del cajón sin decir nada."),
    ("regular", "dolía", "Mariana se rio, pero la verdad le dolía."),
    ("phrase", "se nos hace tarde", "Y ahora vámonos, que se nos hace tarde para la misa de doce."),
    ("phrase", "de todos modos", "No creo que venga, pero de todos modos le guardé un plato."),
    ("enclitic", "platícame", "Pásale, mija. Platícame cómo te fue en la entrevista."),
    ("enclitic", "vámonos", "Y ahora vámonos, que se nos hace tarde para la misa de doce."),
    ("enclitic", "dárselo", "Doña Chuy sacó un sobre del cajón y quiso dárselo."),
    ("enclitic", "platicame", "Ándale, platicame qué pasó con tu primo."),
    ("slang", "ni modo", "Ni modo, doña Chuy. Me dijeron que ahorita no hay vacantes."),
    ("slang", "chamba", "Mija, échale ganas, que la chamba no cae del cielo."),
    ("slang", "qué padre", "¡Qué padre que viniste! Pásale, mija."),
    ("slang", "ahorita", "Me dijeron que ahorita no hay vacantes, que les llame en un mes."),
    ("slang", "fresa", "Se me hace que nomás buscan gente fresa, de esas que hablan inglés."),
    ("slang", "echarle ganas", "Tienes que echarle ganas a la escuela si quieres entrar a la universidad."),
    ("slang", "güey", "¿Qué onda, güey? ¿Vienes a la fiesta o qué?"),
]
EXCERPT = ("Al llegar al pueblo, el sol ya se escondía detrás de los cerros y las campanas de la iglesia "
           "llamaban a misa. Don Chencho, sentado en su banca de siempre, nos saludó con el sombrero y nos "
           "preguntó si veníamos a quedarnos o nomás de pasada. Le dije que ahorita no sabíamos, que dependía "
           "de la chamba. Él se rio despacito, como quien ya ha oído esa historia muchas veces, y nos invitó "
           "un cafecito de olla.")

R: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S")}


def log(msg: str = "") -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------- helpers

def pids_on_ports() -> dict[str, list[int]]:
    out = {}
    for name, port in PORTS.items():
        r = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], capture_output=True, text=True)
        out[name] = [int(x) for x in r.stdout.split()]
    return out


class SocketAudit(threading.Thread):
    """Samples every socket of the stack's processes; flags non-loopback peers."""

    LOOP = re.compile(r"^(127\.0\.0\.1|\[::1\]|::1|localhost|\*)(:|$)")

    def __init__(self, pids: list[int], interval: float = 0.4):
        super().__init__(daemon=True)
        self.pids, self.interval = pids, interval
        self.samples, self.violations, self.listen = 0, set(), set()
        self.stop_ev = threading.Event()

    def run(self) -> None:
        plist = ",".join(map(str, self.pids))
        while not self.stop_ev.is_set():
            r = subprocess.run(["lsof", "-nP", "-a", "-p", plist, "-i"], capture_output=True, text=True)
            self.samples += 1
            for line in r.stdout.splitlines()[1:]:
                name = line.split()[-2] if line.endswith(")") else line.split()[-1]
                if "->" in name:
                    for end in name.split("->"):
                        if not self.LOOP.match(end):
                            self.violations.add(line.strip())
                elif "(LISTEN)" in line:
                    self.listen.add(name)
                elif "UDP" in line and not self.LOOP.match(name):
                    self.violations.add(line.strip())
            self.stop_ev.wait(self.interval)

    def stop(self) -> None:
        self.stop_ev.set()
        self.join(timeout=5)


async def sse(client: httpx.AsyncClient, url: str, stop_after: int | None = None) -> dict:
    t0 = time.perf_counter()
    first, text, meta, n, done = None, "", {}, 0, None       # done: the first complete answer, before any correction
    async with client.stream("GET", url) as r:
        buf = ""
        async for chunk in r.aiter_text():
            buf += chunk
            while "\n\n" in buf:
                block, buf = buf.split("\n\n", 1)
                ev = re.search(r"^event: (.*)$", block, re.M)
                data = json.loads(re.search(r"^data: (.*)$", block, re.M).group(1))
                if ev and ev.group(1) == "token":
                    first = first or time.perf_counter()
                    text += data["t"]
                    n += 1
                    if stop_after and n >= stop_after:
                        return {"text": text, "ttft_ms": (first - t0) * 1000, "aborted": True}
                elif ev and ev.group(1) == "reset":    # withdrawn: it contradicted the dictionary
                    text = ""
                elif ev and ev.group(1) == "done":
                    meta, done = data, done or (time.perf_counter() - t0) * 1000
                elif ev and ev.group(1) == "error":
                    meta = {"error": data.get("message")}
    total = (time.perf_counter() - t0) * 1000
    return {"text": text, "ttft_ms": ((first - t0) * 1000) if first else None, "total_ms": total, "meta": meta,
            "done_ms": done or total}


def q(**kw) -> str:
    return "&".join(f"{k}={quote(str(v))}" for k, v in kw.items() if v)


def footprint_mb(pid: int) -> float | None:
    out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True).stdout
    m = re.search(r"Footprint:\s+([\d.]+)\s+(MB|GB|KB)", out)
    if not m:
        return None
    v = float(m.group(1))
    return v * 1024 if m.group(2) == "GB" else (v / 1024 if m.group(2) == "KB" else v)


# ----------------------------------------------------------------------------- tests

async def test_oxford_and_cards(c: httpx.AsyncClient) -> None:
    log("\n== Oxford card latency (server-side, Server-Timing) ==")
    rows = []
    for cat, term, sent in CASES:
        res = []
        for _ in range(2):
            t0 = time.perf_counter()
            r = await c.get(f"{BRIDGE}/lookup?{q(term=term, sentence=sent)}")
            ttfb = (time.perf_counter() - t0) * 1000
            st = dict(re.findall(r"(\w+);dur=([\d.]+)", r.headers.get("server-timing", "")))
            res.append((float(st.get("oxford", 0)), float(st.get("total", 0)), ttfb, len(r.content)))
        rows.append({"term": term, "oxford_cold_ms": res[0][0], "oxford_warm_ms": res[1][0],
                     "server_total_ms": res[0][1], "client_ms": res[0][2], "html_kb": res[0][3] / 1024})
        log(f"  {term:20} oxford cold {res[0][0]:6.1f} ms  warm {res[1][0]:5.2f} ms  "
            f"server total {res[0][1]:6.1f} ms  client {res[0][2]:6.1f} ms  html {res[0][3] / 1024:5.1f} KB")
    R["cards"] = rows
    R["card_summary"] = {
        "oxford_cold_median_ms": statistics.median(r["oxford_cold_ms"] for r in rows),
        "oxford_cold_max_ms": max(r["oxford_cold_ms"] for r in rows),
        "oxford_warm_median_ms": statistics.median(r["oxford_warm_ms"] for r in rows),
        "server_total_median_ms": statistics.median(r["server_total_ms"] for r in rows),
        "client_median_ms": statistics.median(r["client_ms"] for r in rows),
    }


async def test_glosses(c: httpx.AsyncClient) -> None:
    log("\n== Glosses: cold (LLM) vs cached ==")
    rows = []
    for cat, term, sent in CASES:
        await c.post(f"{BRIDGE}/api/cache/clear?{q(kind='gloss', term=term, sentence=sent)}")
        info = (await c.get(f"{BRIDGE}/api/lookup?{q(term=term, sentence=sent)}")).json()
        cold = await sse(c, f"{BRIDGE}/api/gloss?{q(term=term, sentence=sent)}")
        warm = await sse(c, f"{BRIDGE}/api/gloss?{q(term=term, sentence=sent)}")
        u = cold["meta"].get("usage", {})
        row = {"category": cat, "term": term, "sentence": sent, "oxford_method": info["method"],
               "oxford_source": info["source"], "resolved": info["resolved"],
               "slang": [s["key"] for s in info["slang"]], "gloss": cold["text"].strip(),
               "ttft_ms": cold["ttft_ms"], "total_ms": cold["total_ms"],
               "prompt_tokens": u.get("prompt_tokens"),
               "kv_cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
               "completion_tokens": u.get("completion_tokens"),
               "cached_total_ms": warm["total_ms"], "cached_flag": warm["meta"].get("cached")}
        rows.append(row)
        log(f"  [{cat:8}] {term:18} ttft {cold['ttft_ms']:6.0f} ms  total {cold['total_ms']:6.0f} ms  "
            f"KV {row['kv_cached_tokens']}/{row['prompt_tokens']}  cached {warm['total_ms']:5.1f} ms  "
            f"| {info['source']}:{info['method']} → {info['resolved'][:28]}")
        log(f"             {row['gloss']!r}")
    R["glosses"] = rows
    t = [r["ttft_ms"] for r in rows]
    R["gloss_summary"] = {
        "ttft_median_ms": statistics.median(t), "ttft_p90_ms": sorted(t)[int(len(t) * 0.9) - 1],
        "ttft_max_ms": max(t), "total_median_ms": statistics.median(r["total_ms"] for r in rows),
        "cached_median_ms": statistics.median(r["cached_total_ms"] for r in rows),
        "kv_prefix_reuse": f"{sum(1 for r in rows if (r['kv_cached_tokens'] or 0) > 300)}/{len(rows)} requests reused ≥300 cached tokens",
    }


async def test_dedup(c: httpx.AsyncClient) -> None:
    log("\n== In-flight dedup: 6 identical concurrent requests ==")
    nonce = uuid.uuid4().hex[:6]
    sent = f"El vecino {nonce} nos invitó a platicar un rato en la banqueta."
    before = (await c.get(f"{BRIDGE}/stats")).json()["stats"]
    res = await asyncio.gather(*[sse(c, f"{BRIDGE}/api/gloss?{q(term='banqueta', sentence=sent)}") for _ in range(6)])
    after = (await c.get(f"{BRIDGE}/stats")).json()["stats"]
    d = {k: after.get(k, 0) - before.get(k, 0) for k in ("upstream_calls", "dedup_joins", "requests")}
    same = len({r["text"] for r in res}) == 1
    R["dedup"] = {**d, "identical_texts": same}
    log(f"  requests {d['requests']}, upstream LLM calls {d['upstream_calls']}, joined {d['dedup_joins']}, "
        f"identical output: {same}")


async def test_cancel(c: httpx.AsyncClient) -> None:
    log("\n== Orphan cancellation: abort a long translation mid-stream ==")
    nonce = uuid.uuid4().hex[:6]
    text = EXCERPT.replace("Don Chencho", f"Don Chencho {nonce}")
    before = (await c.get(f"{BRIDGE}/stats")).json()["stats"]
    r = await sse(c, f"{BRIDGE}/api/translate?{q(text=text)}", stop_after=3)
    await asyncio.sleep(0.6)
    after = (await c.get(f"{BRIDGE}/stats")).json()["stats"]
    probe = await sse(c, f"{BRIDGE}/api/gloss?{q(term='banca', sentence=f'Se sentó en su banca de siempre {nonce}.')}")
    R["cancel"] = {"cancelled_orphans": after.get("cancelled_orphans", 0) - before.get("cancelled_orphans", 0),
                   "next_request_ttft_ms": probe["ttft_ms"]}
    log(f"  aborted after 3 tokens -> cancelled jobs: {R['cancel']['cancelled_orphans']}; "
        f"next click ttft {probe['ttft_ms']:.0f} ms")


async def test_translation(c: httpx.AsyncClient) -> None:
    log("\n== Streaming passage translation (4-sentence excerpt) ==")
    r = await sse(c, f"{BRIDGE}/api/translate?{q(text=EXCERPT)}")
    u = r["meta"].get("usage", {})
    words = len(r["text"].split())
    R["translation"] = {"ttft_ms": r["ttft_ms"], "total_ms": r["done_ms"], "checked_ms": r["total_ms"], "words": words,
                        "completion_tokens": u.get("completion_tokens"),
                        "tok_per_s": (u.get("completion_tokens") or 0) / max(0.001, (r["done_ms"] - r["ttft_ms"]) / 1000),
                        "text": r["text"].strip(), "cached_after": None}
    again = await sse(c, f"{BRIDGE}/api/translate?{q(text=EXCERPT)}")
    R["translation"]["cached_after"] = again["total_ms"]
    log(f"  ttft {r['ttft_ms']:.0f} ms, complete {r['done_ms'] / 1000:.1f} s, hard words checked {r['total_ms'] / 1000:.1f} s, "
        f"{R['translation']['tok_per_s']:.1f} tok/s, repeat {again['total_ms']:.1f} ms (cache)")
    log("  " + r["text"].strip().replace("\n", "\n  "))


async def test_deep(c: httpx.AsyncClient) -> None:
    log("\n== Deep explain ==")
    term, sent = "se me hace", "Se me hace que nomás buscan gente fresa, de esas que hablan inglés."
    await c.post(f"{BRIDGE}/api/cache/clear?{q(kind='deep', term=term, sentence=sent)}")
    r = await sse(c, f"{BRIDGE}/api/deep?{q(term=term, sentence=sent)}")
    R["deep"] = {"term": term, "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"], "text": r["text"].strip()}
    log(f"  ttft {r['ttft_ms']:.0f} ms, total {r['total_ms'] / 1000:.1f} s")
    log("  " + r["text"].strip().replace("\n", "\n  "))


async def test_lute(c: httpx.AsyncClient) -> None:
    log("\n== LUTE integration ==")
    dbp = Path.home() / "Library/Application Support/Lute3/lute.db"
    con = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
    row = con.execute("SELECT BkID FROM books WHERE BkTitle LIKE 'La tiendita%' ORDER BY BkID DESC").fetchone()
    dicts = con.execute("SELECT LdUseFor, LdType, LdDictURI FROM languagedicts d JOIN languages l ON l.LgID=d.LdLgID "
                        "WHERE l.LgName='Spanish' AND LdIsActive=1").fetchall()
    con.close()
    book_id = row[0] if row else None
    r = await c.get(f"{LUTE}/read/{book_id}")
    js = await c.get(f"{LUTE}/bridge-ext/lute_bridge.js")
    home = await c.get(f"{LUTE}/")
    R["lute"] = {"book_id": book_id, "read_status": r.status_code,
                 "script_injected": "lute_bridge.js" in r.text and "__SPANISH_BRIDGE__" in r.text,
                 "csp_on_lute_pages": "default-src 'self'" in r.headers.get("content-security-policy", ""),
                 "csp_on_home": bool(home.headers.get("content-security-policy")),
                 "bridge_js_status": js.status_code, "active_spanish_dicts": dicts}
    log(f"  /read/{book_id}: {r.status_code}, script injected {R['lute']['script_injected']}, "
        f"CSP {R['lute']['csp_on_lute_pages']}; active Spanish dictionaries: {dicts}")


def memory(pids: dict[str, list[int]]) -> None:
    mem = {n: round(sum(footprint_mb(p) or 0 for p in ps), 1) for n, ps in pids.items()}
    R["memory_mb"] = {**mem, "total": round(sum(mem.values()), 1)}
    log(f"\n== Memory (phys footprint) ==\n  {R['memory_mb']}")
    vm = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    R["swap"] = vm
    log(f"  swap: {vm}")


# ----------------------------------------------------------------------------- lifecycle

def start_stack(sandbox: bool) -> tuple[subprocess.Popen, float, list[str]]:
    busy = [n for n, ps in pids_on_ports().items() if ps]
    if busy:
        sys.exit(f"--full needs free ports, but these are in use: {busy}. Stop the running stack first.")
    cmd = [str(ROOT / "start.sh")]
    if sandbox:
        cmd = ["sandbox-exec", "-p", SANDBOX, *cmd]
    t0 = time.time()
    env = {**os.environ, "BRIDGE_ENGINE": "local", "BRIDGE_WEB": "off"}   # offline: no online model, no web dictionary
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        lines.append(line.rstrip())
        log("  | " + line.rstrip())
        if "Ready in" in line:
            break
        if "ERROR" in line or p.poll() is not None:
            sys.exit("stack failed to start")
    return p, time.time() - t0, lines


def stop_stack(p: subprocess.Popen, child_pids: list[int]) -> None:
    log("\n== Shutdown (SIGINT to the launcher, i.e. Ctrl+C) ==")
    t0 = time.time()
    p.send_signal(signal.SIGINT)
    try:
        rest = p.communicate(timeout=30)[0]
    except subprocess.TimeoutExpired:
        p.kill()
        rest = ""
    dt = time.time() - t0
    for line in (rest or "").splitlines():
        log("  | " + line)
    time.sleep(0.5)
    alive = []
    for pid in child_pids:
        try:
            os.kill(pid, 0)
            alive.append(pid)
        except ProcessLookupError:
            pass
    leftovers = subprocess.run(["pgrep", "-f", "mlx_runner.py|spanish_bridge:app|lute_launcher.py"],
                               capture_output=True, text=True).stdout.split()
    ports = {n: ps for n, ps in pids_on_ports().items() if ps}
    R["shutdown"] = {"seconds": round(dt, 2), "exit_code": p.returncode, "alive_children": alive,
                     "matching_processes": leftovers, "ports_still_listening": ports}
    log(f"  stopped in {dt:.1f}s, exit code {p.returncode}; lingering children {alive or 'none'}; "
        f"matching processes {leftovers or 'none'}; ports in use {ports or 'none'}")


# ----------------------------------------------------------------------------- report

def write_report() -> None:
    (ROOT / "tests" / "results.json").write_text(json.dumps(R, indent=2, ensure_ascii=False))
    L = [f"# Benchmark results ({R['started']})", ""]
    if "startup_s" in R:
        L += [f"- Startup to ready: **{R['startup_s']:.1f} s**" + (" (sandboxed: non-loopback network denied)" if R.get("sandbox") else "")]
    if "offline" in R:
        o = R["offline"]
        L += [f"- Offline socket audit: {o['samples']} samples, **{len(o['violations'])} non-loopback connections**; "
              f"listening sockets: {', '.join(sorted(o['listening']))}"]
    if "card_summary" in R:
        s = R["card_summary"]
        L += [f"- Oxford lookup: cold median {s['oxford_cold_median_ms']:.1f} ms (max {s['oxford_cold_max_ms']:.1f}), "
              f"warm median {s['oxford_warm_median_ms']:.2f} ms; card server total median {s['server_total_median_ms']:.1f} ms, "
              f"client median {s['client_median_ms']:.1f} ms"]
    if "gloss_summary" in R:
        s = R["gloss_summary"]
        L += [f"- Gloss (uncached): first token median **{s['ttft_median_ms']:.0f} ms** (p90 {s['ttft_p90_ms']:.0f}, "
              f"max {s['ttft_max_ms']:.0f}), complete median {s['total_median_ms']:.0f} ms; cached repeat median "
              f"**{s['cached_median_ms']:.1f} ms**; {s['kv_prefix_reuse']}"]
    if "dedup" in R:
        d = R["dedup"]
        L += [f"- Dedup: {d['requests']} identical concurrent requests → **{d['upstream_calls']} LLM call** "
              f"({d['dedup_joins']} joined), identical output: {d['identical_texts']}"]
    if "cancel" in R:
        L += [f"- Abort mid-stream: {R['cancel']['cancelled_orphans']} job cancelled; next click first token "
              f"{R['cancel']['next_request_ttft_ms']:.0f} ms"]
    if "translation" in R:
        t = R["translation"]
        L += [f"- Passage translation: first token **{t['ttft_ms']:.0f} ms**, complete {t['total_ms'] / 1000:.1f} s "
              f"({t['tok_per_s']:.1f} tok/s); repeat {t['cached_after']:.1f} ms"]
    if "memory_mb" in R:
        m = R["memory_mb"]
        L += [f"- Memory: mlx {m.get('mlx', 0) / 1024:.2f} GB, bridge {m.get('bridge', 0):.0f} MB, "
              f"LUTE {m.get('lute', 0):.0f} MB → **{m['total'] / 1024:.2f} GB** total"]
    if "shutdown" in R:
        s = R["shutdown"]
        ok = not s["alive_children"] and not s["matching_processes"] and not s["ports_still_listening"]
        L += [f"- Ctrl+C shutdown: {s['seconds']} s, lingering processes: **{'none' if ok else s}**"]
    if "glosses" in R:
        L += ["", "| type | term | Oxford path | first token | gloss |", "|---|---|---|---|---|"]
        for g in R["glosses"]:
            gl = g["gloss"].replace("\n", " ").replace("|", "/")
            L += [f"| {g['category']} | {g['term']} | {g['oxford_source']}:{g['oxford_method']} → {g['resolved'][:24]} "
                  f"| {g['ttft_ms']:.0f} ms | {gl} |"]
    if "translation" in R:
        L += ["", "**Excerpt:** " + EXCERPT, "", "**Translation:** " + R["translation"]["text"]]
    if "deep" in R:
        L += ["", f"**Deep explain ({R['deep']['term']}):**", "", R["deep"]["text"]]
    (ROOT / "tests" / "RESULTS.md").write_text("\n".join(L) + "\n")
    log(f"\nWrote tests/RESULTS.md and tests/results.json")


async def run_tests() -> None:
    async with httpx.AsyncClient(timeout=180, trust_env=False) as c:
        h = (await c.get(f"{BRIDGE}/health")).json()
        if not h.get("mlx"):
            sys.exit("mlx_lm.server is not reachable through the bridge")
        await test_lute(c)
        await test_oxford_and_cards(c)
        await test_glosses(c)
        await test_dedup(c)
        await test_cancel(c)
        await test_translation(c)
        await test_deep(c)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="start and stop the stack itself")
    ap.add_argument("--sandbox", action="store_true", help="with --full: deny non-loopback network (sandbox-exec)")
    args = ap.parse_args()
    proc = None
    if args.full:
        log("== Startup ==")
        proc, R["startup_s"], R["startup_log"] = start_stack(args.sandbox)
        R["sandbox"] = args.sandbox
    pids = pids_on_ports()
    all_pids = [p for ps in pids.values() for p in ps]
    audit = SocketAudit(all_pids)
    audit.start()
    try:
        asyncio.run(run_tests())
    finally:
        audit.stop()
        R["offline"] = {"samples": audit.samples, "violations": sorted(audit.violations),
                        "listening": sorted(audit.listen)}
        log(f"\n== Offline audit ==\n  {audit.samples} lsof samples, non-loopback connections: "
            f"{len(audit.violations)}; listening: {sorted(audit.listen)}")
        for v in sorted(audit.violations):
            log("  VIOLATION " + v)
        memory(pids)
        if proc:
            stop_stack(proc, all_pids)
        write_report()


if __name__ == "__main__":
    main()
