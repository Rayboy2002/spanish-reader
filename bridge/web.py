"""Live web dictionaries for what the local ones lack. Optional: off = no request ever leaves the machine.

  asale      Diccionario de americanismos (the Spanish-language academies): regional senses with their countries,
             e.g. arrimado, curado (pulque mixed with fruit juice). https://www.asale.org/damer
  wikipedia  who or what a capitalized name is (short description + English title), from es.wikipedia.org

What is sent: single words and names, never the sentence, the book or anything about the reader.
Manners: one request at a time per site, spaced as the site asks (asale.org: 5 s, its robots.txt), and every
answer, "not found" included, is kept in the SQLite cache, so a word is asked for once.
Speed: when a reading page opens, its rare words are looked up in the background (prepare), so clicks normally find
their evidence ready. A click on a word not fetched yet waits at most CLICK_WAIT_S; after that Gemma answers from the
local evidence and the web answer is there next time.
Offline: failures pause a source (30 s, doubling to 10 min); nothing else changes.
"""
from __future__ import annotations

import asyncio
import html
import logging
import re
import time
from dataclasses import dataclass, field
from urllib.parse import quote

import httpx

from .spanish import fold
from .store import Store

log = logging.getLogger("bridge.web")
USER_AGENT = "spanish-reader/1.0 (personal reading aid)"      # deliberately says nothing about the user
CLICK_WAIT_S = 1.2
NEGATIVE_DAYS = 120                                           # ask again about unknown words after this long
QUEUE_MAX = 60


# ----------------------------------------------------------------------------- Diccionario de americanismos

_C = r"(?:EU|Mx|Gu|Ho|ES|Ni|CR|Pa|Cu|RD|PR|Co|Ve|Ec|Pe|Bo|Ch|Py|Ar|Ur)(?::[NSEOC](?:[NSEOC]|,(?=[NSEOC]\b))*)?"
_SENSE = re.compile(rf"^(?P<pos>[^A-Z]*?)\s*(?P<where>{_C}(?:\s*[,;]\s*{_C})*)(?P<rur>\s*,?\s*rur)?\.\s*(?P<def>.+)$")
_MARKS = re.compile(r"\.\s+(?=(?:p\.u\b|pop\b|cult\b|vulg\b|esm\b|euf\b|obsol\b|desp\b|fest\b|juv\b|est\b|delinc\b|"
                    r"drog\b|inf\b|prest\b|espon\b|rur\b|hiperb\b|metaf\b|sinéc))")
_FLAG = {"vulg": "vulgar", "desp": "derogatory", "obsol": "old", "rur": "rural", "fest": "humorous"}


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment))).strip()


def _sense(text: str) -> dict | None:
    m = _SENSE.match(text)
    if not m:
        return None
    definition, *marks = _MARKS.split(m["def"], maxsplit=1)
    flags = [v for k, v in _FLAG.items() if marks and re.search(rf"\b{k}\b", marks[0])]
    groups = m["where"].split(";")                     # "Mx, Gu; Pa, Ar, rur." = rural in Panama and Argentina
    if m["rur"] and "rural" not in flags and (len(groups) == 1 or "Mx" in groups[-1]):
        flags.append("rural")
    definition = re.sub(r"^(?:(?:pop|cult|vulg|esm|euf|desp|fest)\b[^.]*\.\s*)+|\s*◆.*$", "", definition)
    definition = re.sub(r"^Referid[oa] a (?:una )?(?:persona|cosa)(?: o (?:persona|cosa|animal))?,\s*", "", definition)
    return {"where": re.findall(r"\b(EU|Mx|Gu|Ho|ES|Ni|CR|Pa|Cu|RD|PR|Co|Ve|Ec|Pe|Bo|Ch|Py|Ar|Ur)\b", m["where"]),
            "def": definition.strip(" ."), "flags": flags}


def parse_asale(page: str) -> dict:
    """{"senses": [{head, where, def, flags}], "phrases": [{phrase, where, def, flags}]}; {} = no such word."""
    i = page.find('id="resultados"')
    if i < 0:
        raise ValueError("unexpected page")
    j = page.rfind("</entry>")
    if j < i:
        return {}
    head, base, phrase = "", "", ""
    senses, phrases = [], []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", page[i:j], re.S):
        cells = [c for c in (_text(td) for td in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)) if c]
        if len(cells) == 1 and 'class="da8"' in row:   # a new entry: "arrimado, -a."
            head = re.sub(r"\s*\(Del? .*$", "", cells[0]).strip(" .")
            base, phrase = re.split(r"[,(]", head)[0].strip(), ""
            continue
        if not cells:
            continue
        if "ǁ" in cells[0] or (len(cells) > 1 and "ǁ" in cells[1]):       # a set phrase: "a. ǁ a la ~."
            p, sep, rest = cells[-1].partition(". loc.")
            if not sep:
                p, sep, rest = cells[-1].partition(". fr.")
            phrase = re.sub(r"\s+", " ", p.replace("~", base)).strip(" .")
            s = _sense(re.sub(r"^[^A-Z]*?(?=[A-Z])", "", rest)) if sep else None
            if s:
                phrases.append({"phrase": phrase, **s})
            continue
        if cells[0].startswith(("■", "□", "◪", "●", "◆", "▶")):
            phrase = "" if cells[0].startswith("▶") else phrase
            continue
        s = _sense(cells[-1])
        if s and phrase and re.match(r"^[ivx]+\.$", cells[0]):
            phrases.append({"phrase": phrase, **s})
        elif s and not phrase:
            senses.append({"head": head, **s})
    return {"senses": senses, "phrases": phrases} if senses or phrases else {}


# ----------------------------------------------------------------------------- Wikipedia

def parse_wikipedia(data: dict) -> dict:
    pages = (data.get("query") or {}).get("pages") or []
    p = pages[0] if pages else {}
    if not p or p.get("missing") or p.get("invalid") or "disambiguation" in (p.get("pageprops") or {}):
        return {}
    first = re.sub(r"\s*\([^)]*\)|\u200b|\[\d+\]", "", p.get("extract") or "").split("\n")[0].strip()
    en = next((x.get("title", "") for x in p.get("langlinks") or []), "")
    desc = (p.get("description") or "").strip()
    return {"title": p.get("title", ""), "en": en, "desc": desc, "text": first[:260]} if (desc or first) else {}


# ----------------------------------------------------------------------------- sources

@dataclass
class Source:
    name: str
    label: str
    every_s: float                                     # pause between requests
    timeout_s: float
    last: float = 0.0
    hold_until: float = 0.0
    fails: int = 0
    note: str = ""
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    queue: list[str] = field(default_factory=list)
    worker: asyncio.Task | None = None
    pending: dict[str, asyncio.Task] = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        return time.monotonic() >= self.hold_until

    def failed(self, why: str, wait_s: float | None = None) -> None:
        self.fails += 1
        self.note = why
        self.hold_until = time.monotonic() + (wait_s or min(600, 30 * 2 ** (self.fails - 1)))

    def ok(self) -> None:
        self.fails, self.note, self.hold_until = 0, "", 0.0


class Web:
    def __init__(self, store: Store, enabled=lambda: True):
        self.store, self.enabled = store, enabled
        self.sources = {"asale": Source("asale", "Diccionario de americanismos", 5.0, 9.0),
                        "wikipedia": Source("wikipedia", "Wikipedia", 2.0, 6.0)}
        self._client: httpx.AsyncClient | None = None
        self.requests = 0

    def client(self) -> httpx.AsyncClient:             # created on first use: no client, no socket when off
        if self._client is None:
            self._client = httpx.AsyncClient(headers={"User-Agent": USER_AGENT, "Accept-Language": "es"},
                                             follow_redirects=True, trust_env=False, timeout=10)
        return self._client

    async def close(self) -> None:
        for s in self.sources.values():
            for t in [s.worker, *s.pending.values()]:
                if t:
                    t.cancel()
        if self._client:
            await self._client.aclose()

    # ---- cache

    @staticmethod
    def key(word: str) -> str:
        return " ".join((word or "").lower().split())

    def cached(self, source: str, word: str) -> dict | None:
        """The stored answer ({} = the source has nothing), or None if it was never asked."""
        row = self.store.get_web(source, self.key(word))
        if row is None:
            return None
        data, fetched = row
        if not data and time.time() - fetched > NEGATIVE_DAYS * 86400 and self.enabled():
            return None
        return data

    # ---- fetching

    async def _request(self, source: str, word: str) -> dict:
        if source == "asale":
            r = await self.client().get("https://www.asale.org/damer/" + quote(word, safe=""),
                                        timeout=self.sources[source].timeout_s)
            r.raise_for_status()
            return parse_asale(r.text)
        r = await self.client().get("https://es.wikipedia.org/w/api.php", timeout=self.sources[source].timeout_s, params={
            "action": "query", "titles": word, "redirects": 1, "prop": "description|extracts|langlinks|pageprops",
            "ppprop": "disambiguation", "lllang": "en", "exintro": 1, "explaintext": 1, "exsentences": 1,
            "format": "json", "formatversion": 2})
        r.raise_for_status()
        return parse_wikipedia(r.json())

    async def _fetch(self, source: str, word: str) -> dict | None:
        """One polite request; None = it failed (nothing is stored)."""
        s = self.sources[source]
        async with s.lock:
            have = self.cached(source, word)
            if have is not None or not self.enabled() or not s.ready:
                return have
            wait = s.last + s.every_s - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            s.last = time.monotonic()
            self.requests += 1
            try:
                data = await self._request(source, word)
            except httpx.HTTPStatusError as e:
                code = e.response.status_code
                if code == 404:
                    data = {}
                else:
                    retry = e.response.headers.get("retry-after", "")
                    s.failed(f"HTTP {code}", float(retry) if retry.isdigit() else (120 if code == 429 else None))
                    return None
            except (httpx.HTTPError, ValueError) as e:
                s.failed(type(e).__name__)
                return None
            finally:
                s.last = time.monotonic()
            s.ok()
            self.store.put_web(source, self.key(word), data)
            return data

    def _start(self, source: str, word: str) -> asyncio.Task:
        s, k = self.sources[source], self.key(word)
        t = s.pending.get(k)
        if t is None or t.done():
            t = asyncio.create_task(self._fetch(source, word))
            s.pending[k] = t
            t.add_done_callback(lambda _t: s.pending.pop(k, None))
        return t

    async def get(self, source: str, word: str, wait_s: float = CLICK_WAIT_S) -> dict | None:
        """For a click: the cached answer, else a request now if the source is free soon enough.
        None = not available in time (the request goes on in the background)."""
        have = self.cached(source, word)
        s = self.sources[source]
        if have is not None or not self.enabled() or not s.ready:
            return have
        due = s.last + s.every_s - time.monotonic()
        task = self._start(source, word) if not s.lock.locked() or self.key(word) in s.pending else None
        if task is None:                               # the background worker is busy: next in line
            s.queue = [word, *[w for w in s.queue if self.key(w) != self.key(word)]]
            return None
        if due > wait_s:
            return None
        done, _ = await asyncio.wait({task}, timeout=wait_s)
        return task.result() if done and not task.cancelled() else None

    async def wait(self, source: str, word: str, timeout_s: float) -> dict | None:
        """The answer for a word that may first have to wait its turn (at the head of the queue)."""
        s, end = self.sources[source], time.monotonic() + timeout_s
        if self.cached(source, word) is None and self.enabled() and s.ready:
            s.queue = [word, *[w for w in s.queue if self.key(w) != self.key(word)]]
            if self.key(word) not in s.pending and (s.worker is None or s.worker.done()):
                s.worker = asyncio.create_task(self._work(source))
        while time.monotonic() < end and self.cached(source, word) is None and self.enabled() and s.ready:
            await asyncio.sleep(0.15)
        return self.cached(source, word)

    # ---- background lookups for the open page

    def prepare(self, source: str, words: list[str]) -> int:
        """Queue words of the page being read (most useful first); replaces what an earlier page left over."""
        if not self.enabled():
            return 0
        s = self.sources[source]
        s.queue = [w for w in dict.fromkeys(words) if self.cached(source, w) is None][:QUEUE_MAX]
        if s.queue and (s.worker is None or s.worker.done()):
            s.worker = asyncio.create_task(self._work(source))
        return len(s.queue)

    async def _work(self, source: str) -> None:
        s = self.sources[source]
        while s.queue and self.enabled():
            if not s.ready:
                await asyncio.sleep(min(30, max(1, s.hold_until - time.monotonic())))
                continue
            word = s.queue.pop(0)
            if await self._start(source, word) is None and s.fails < 3 and self.cached(source, word) is None:
                s.queue.append(word)                   # a slow page: try again later
            if s.fails >= 6:
                s.queue.clear()

    def status(self) -> dict:
        now = time.monotonic()
        return {"enabled": self.enabled(), "requests": self.requests, "cached": self.store.web_counts(),
                "sources": {k: {"label": s.label, "queued": len(s.queue), "state": s.note and
                                (f"{s.note}, next try in {max(0, round(s.hold_until - now))} s") or "ok"}
                            for k, s in self.sources.items()}}


# ----------------------------------------------------------------------------- evidence

_NEAR = {"EU": "US", "Gu": "Guatemala", "Ho": "Honduras", "ES": "El Salvador", "Ni": "Nicaragua"}


def regional_senses(data: dict | None, known: bool, limit: int = 2) -> list[dict]:
    """Senses used in Mexico; for words no local dictionary knows, also those of neighbouring countries."""
    senses = (data or {}).get("senses") or []
    mx = [s for s in senses if "Mx" in s["where"]]
    if not mx and not known:
        mx = [s for s in senses if set(s["where"]) & set(_NEAR)]
    return mx[:limit]


def sense_line(s: dict) -> str:
    where = "Mexico" if "Mx" in s["where"] else "/".join(_NEAR[c] for c in s["where"] if c in _NEAR)
    flags = "".join(f", {f}" for f in s["flags"])
    return f"[{where}{flags}] {s['def'][:170]}"


def regional_phrases(data: dict | None) -> list[dict]:
    return [p for p in (data or {}).get("phrases") or [] if "Mx" in p["where"]]


def name_line(data: dict | None, name: str) -> str:
    """"Tin Tan: actor y comediante mexicano (English: Germán Valdés)"; "" when it may be someone else."""
    if not data:
        return ""
    a, b = fold(name), fold(data.get("title", ""))
    if a not in b and b not in a and a not in fold(data.get("text", "")):
        return ""
    en = data.get("en", "")
    what = data.get("desc") or data.get("text", "")
    return f"{data['title']}: {what[:150]}" + (f" (English title: {en})" if en and fold(en) != b else "")
