"""Streaming LLM client: SQLite cache, single-flight dedup, local engine + optional online engines.

Engines (all speak the OpenAI chat-completions SSE protocol):
- local: mlx_lm.server on 127.0.0.1 (Gemma 4 E4B); always works offline;
- deepseek / google / openrouter: only when the user selected an online model (bridge/online.py).

- A cached result is returned immediately (one chunk).
- Identical in-flight requests (same kind+key) attach to one upstream generation and
  replay its tokens; inference never runs twice for the same key.
- An online job whose request fails before the first token (no network, nothing received
  within a deadline, HTTP 401/402/403/404/429/5xx, empty answer) is answered by the local
  model instead. That result is cached under the local key, so the next click tries the online
  model again, unless a circuit breaker (online.Health, per provider and per model) holds it off.
- A caller may pass check(text): when it objects to the local model's finished answer (bridge/verify.py: it
  contradicts the dictionary), the listeners get a "reset" event and the model answers once more with the
  objection in the question. Only the final answer is cached.
- When the last listener disconnects, long jobs (translate/deep) are cancelled: closing
  the upstream stream makes mlx_lm.server stop generating (its stream loop calls
  ctx.stop() on a broken pipe). Short glosses run to completion and get cached.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import AsyncIterator, Callable

import httpx

from . import online as ol
from .store import Store

log = logging.getLogger("bridge.llm")


@dataclass(frozen=True)
class Route:
    engine: str               # "local" | "deepseek" | "google" | "openrouter"
    model: str                # online: a key of online.MODELS
    effort: str = "none"      # reasoning effort; "none" = thinking off (or the model's lowest level)
    variant: str = ""         # local LoRA adapter id (name@mtime), "" = base model

    @property
    def online(self) -> bool:
        return self.engine != "local"

    @property
    def info(self) -> ol.ModelInfo | None:
        return ol.MODELS.get(self.model) if self.online else None

    @property
    def thinking(self) -> bool:
        m = self.info
        return bool(m and m.think_for(self.effort))

    @property
    def slow_start(self) -> bool:
        m = self.info
        return bool(m and m.slow_start(self.effort))

    @property
    def tag(self) -> str:
        """Cache-key component; "" for the base local model, so its existing cache keys stay valid."""
        if self.online:
            return f"{self.engine}:{self.model}:{self.effort}"
        return f"local:{self.variant}" if self.variant else ""

    @property
    def label(self) -> str:
        if not self.online:
            return "Gemma 4 (local" + (", fine-tuned)" if self.variant else ")")
        m = self.info
        return (m.label if m else self.model) + ("" if self.effort == "none" else f" · thinking {self.effort}")


RESET = "\x00reset"              # in Job.chunks: drop everything before it


@dataclass
class Retry:
    messages: list[dict]                          # ask again with these
    accept: Callable[[str], str]                  # second answer -> text to show (it may be replaced)


@dataclass
class Req:
    messages: list[dict]
    max_tokens: int
    temperature: float
    stop: list[str] | None
    check: Callable[[str], Retry | None] | None = None


@dataclass
class Job:
    kind: str
    key: str
    route: Route
    cancel_when_orphaned: bool
    fallback: tuple[Route, str] | None = None     # the local route and its cache key
    note: str = ""                                # why the local model answered an online request
    used: Route | None = None
    chunks: list[str] = field(default_factory=list)
    done: bool = False
    cancelled: bool = False
    error: str | None = None
    listeners: int = 0
    t_start: float = field(default_factory=time.perf_counter)
    t_first: float | None = None
    t_end: float | None = None
    usage: dict = field(default_factory=dict)
    cost: float = 0.0
    task: asyncio.Task | None = None
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)

    def text(self) -> str:
        parts = self.chunks
        if RESET in parts:
            parts = parts[len(parts) - parts[::-1].index(RESET):]
        return "".join(parts)

    def meta(self) -> dict:
        r = self.used or self.route
        m = {"kind": self.kind, "cached": False, "usage": self.usage, "engine": r.label, "online": r.online}
        if self.note:
            m["fallback"] = self.note
        if self.cost:
            m["cost_usd"] = round(self.cost, 7)
        if self.t_first:
            m["ttft_ms"] = round((self.t_first - self.t_start) * 1000)
        if self.t_end:
            m["total_ms"] = round((self.t_end - self.t_start) * 1000)
        return m


class _StaleConnection(Exception):
    """A kept-alive connection was closed by the server before any data: retry once."""


class LLM:
    def __init__(self, base_url: str, model: str, store: Store, online: ol.Online | None = None,
                 adapter: str = ""):
        self.model = model
        self.local = Route("local", model, variant=adapter)
        self.store = store
        self.online = online
        self.client = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(connect=3.0, read=180.0, write=10.0, pool=10.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=8),
            trust_env=False,          # never pick up proxy settings: localhost only
        )
        self.inflight: dict[tuple[str, str], Job] = {}
        self.stats: Counter = Counter()
        self.recent: list[dict] = []

    async def close(self) -> None:
        for job in list(self.inflight.values()):
            if job.task:
                job.task.cancel()
        await self.client.aclose()

    async def healthy(self) -> bool:
        try:
            r = await self.client.get("/health", timeout=2.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    # ------------------------------------------------------------------ public

    async def stream(self, kind: str, key: str, messages: list[dict], *, max_tokens: int,
                     temperature: float = 0.2, cancel_when_orphaned: bool = True,
                     stop: list[str] | None = None, route: Route | None = None,
                     fallback: tuple[Route, str] | None = None,
                     note: str = "", check: Callable[[str], Retry | None] | None = None,
                     ) -> AsyncIterator[tuple[str, object]]:
        """Yields ("token", str) events, ("reset", {}) when the text so far is withdrawn (see check), and
        finally ("done", meta) or ("error", msg).
        route: engine to ask (default local); fallback: (local route, its cache key) used when an
        online route fails before its first token; note: why an online request was routed locally."""
        route = route or self.local
        self.stats["requests"] += 1
        cached = self.store.get(kind, key)
        if cached is not None:
            self.stats["cache_hits"] += 1
            yield "token", cached
            meta = {"kind": kind, "cached": True, "engine": route.label, "online": route.online}
            if note:
                meta["fallback"] = note
            yield "done", meta
            return

        job = self.inflight.get((kind, key))
        if job is None:
            job = Job(kind, key, route, cancel_when_orphaned, fallback=fallback, note=note)
            self.inflight[(kind, key)] = job
            job.task = asyncio.create_task(self._run(job, Req(messages, max_tokens, temperature, stop, check)))
            self.stats["upstream_calls"] += 1
        else:
            self.stats["dedup_joins"] += 1

        job.listeners += 1
        i = 0
        try:
            while True:
                async with job.cond:
                    while i >= len(job.chunks) and not job.done:
                        await job.cond.wait()
                    new, i, finished = job.chunks[i:], len(job.chunks), job.done
                for c in new:
                    yield ("reset", {}) if c == RESET else ("token", c)
                if finished and i >= len(job.chunks):
                    break
            if job.error:
                yield "error", job.error
            else:
                yield "done", job.meta()
        finally:
            job.listeners -= 1
            if job.listeners == 0 and not job.done and job.cancel_when_orphaned and job.task:
                self.stats["cancelled_orphans"] += 1
                job.task.cancel()

    async def complete(self, kind: str, key: str, messages: list[dict], **kw) -> tuple[str, dict]:
        parts, meta = [], {}
        async for ev, data in self.stream(kind, key, messages, **kw):
            if ev == "token":
                parts.append(data)
            elif ev == "reset":
                parts.clear()
            elif ev == "done":
                meta = data
            elif ev == "error":
                raise RuntimeError(data)
        return "".join(parts), meta

    async def warmup(self, conversations: list[list[dict]]) -> list[dict]:
        """Prefill each static system prompt (so mlx checkpoints its KV prefix) with a
        realistic user message, twice, so Metal kernels for typical prefill sizes are
        compiled before the first real click. Results are not cached."""
        out = []
        for msgs in conversations:
            for _ in range(2):
                t0 = time.perf_counter()
                body = {"model": self.model, "max_tokens": 2, "temperature": 0.0, "messages": msgs}
                try:
                    r = await self.client.post("/v1/chat/completions", json=body)
                    usage = r.json().get("usage", {})
                except (httpx.HTTPError, ValueError) as e:
                    usage = {"error": str(e)}
                out.append({"ms": round((time.perf_counter() - t0) * 1000), "usage": usage})
        return out

    async def ping(self, system_prompt: str) -> None:
        """One-token request on a cached system prompt: touches every layer, so the model's
        memory is paged back in after an idle period. Errors are ignored."""
        body = {"model": self.model, "max_tokens": 1, "temperature": 0.0,
                "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": "ok"}]}
        t0 = time.perf_counter()
        try:
            await self.client.post("/v1/chat/completions", json=body)
            self.stats["keepwarm"] += 1
            self.recent.append({"kind": "keepwarm", "total_ms": round((time.perf_counter() - t0) * 1000)})
            del self.recent[:-100]
        except httpx.HTTPError:
            pass

    def snapshot(self) -> dict:
        stats = dict(self.stats)
        if "online_usd" in stats:
            stats["online_usd"] = round(stats["online_usd"], 6)
        return {"stats": stats, "inflight": [
            {"kind": j.kind, "engine": (j.used or j.route).label, "listeners": j.listeners, "chunks": len(j.chunks)}
            for j in self.inflight.values()], "recent": self.recent[-20:]}

    # ------------------------------------------------------------------ worker

    async def _push(self, job: Job, chunk: str) -> None:
        async with job.cond:
            if job.t_first is None:
                job.t_first = time.perf_counter()
            job.chunks.append(chunk)
            job.cond.notify_all()

    def _online_failed(self, e: ol.UpstreamError, route: Route) -> None:
        if self.online and route.online and route.model in ol.MODELS:
            self.online.provider(route.model).fail(e, route.model)

    async def _run(self, job: Job, req: Req) -> None:
        cache_key = job.key
        try:
            try:
                await self._generate(job, job.route, req)
            except ol.UpstreamError as e:
                if job.chunks or not job.fallback:
                    raise
                self._online_failed(e, job.route)
                job.note = e.reason
                fb_route, cache_key = job.fallback
                self.stats["fallbacks"] += 1
                log.info("online %s failed (%s); the local model answers", job.kind, e.reason)
                job.usage, job.cost = {}, 0.0
                await self._generate(job, fb_route, req)
            if req.check and not (job.used or job.route).online:
                await self._recheck(job, req)
            text = job.text().strip()
            job.t_end = time.perf_counter()
            if text:
                self.store.put(job.kind, cache_key, text, job.meta())
        except asyncio.CancelledError:
            job.cancelled = True
            job.error = "cancelled"
        except ol.UpstreamError as e:
            self._online_failed(e, job.used or job.route)
            self.stats["errors"] += 1
            job.error = e.reason
            log.warning("online job failed: %s", e.reason)
        except (httpx.HTTPError, RuntimeError, ValueError) as e:
            self.stats["errors"] += 1
            job.error = f"{type(e).__name__}: {e}"
            log.warning("LLM job failed: %s", job.error)
        finally:
            job.t_end = job.t_end or time.perf_counter()
            self.inflight.pop((job.kind, job.key), None)
            self.recent.append({**job.meta(), "cancelled": job.cancelled, "error": job.error})
            del self.recent[:-100]
            async with job.cond:
                job.done = True
                job.cond.notify_all()

    async def _recheck(self, job: Job, req: Req) -> None:
        """Let the caller object to the answer; then ask once more and keep what it accepts."""
        retry = req.check(job.text())
        if not retry:
            return
        self.stats["rechecks"] += 1
        await self._push(job, RESET)
        await self._generate(job, job.used or job.route, replace(req, messages=retry.messages, check=None))
        second = job.text()
        final = retry.accept(second)
        if final.strip() != second.strip():
            await self._push(job, RESET)
            await self._push(job, final)

    async def _generate(self, job: Job, route: Route, req: Req) -> None:
        job.used = route
        if not route.online:
            payload = {"model": route.model, "messages": req.messages, "max_tokens": req.max_tokens,
                       "temperature": req.temperature, "stream": True,
                       "stream_options": {"include_usage": True}}
            if req.stop:
                payload["stop"] = req.stop
            await self._sse(job, self.client, "/v1/chat/completions", payload)
            return

        m = route.info
        if not self.online or not m:
            raise ol.UpstreamError(f"unknown online model {route.model!r}", 0, scope="model")
        prov = self.online.provider(route.model)
        headers = prov.headers()
        if not headers:
            raise ol.UpstreamError(f"no {prov.label} API key", 0)
        payload, one_line = ol.chat_payload(m, route.effort, req.messages, req.max_tokens, req.temperature,
                                            req.stop)
        for attempt in (1, 2):
            try:
                await self._sse(job, prov.client, "/chat/completions", payload, headers, prov=prov,
                                first_deadline=ol.first_deadline(job.kind, route.slow_start), one_line=one_line)
                break
            except _StaleConnection:
                if attempt == 2:
                    raise ol.UpstreamError(f"{prov.label} closed the connection", 0, scope="model") from None
        job.cost = self.online.cost(route.model, job.usage)
        prov.ok(route.model)
        self.online.saw_billing(route.model)
        self.stats["online_calls"] += 1
        self.stats["online_usd"] += job.cost
        self.store.add_spend(route.model, job.kind, job.usage, job.cost)

    async def _sse(self, job: Job, client: httpx.AsyncClient, path: str, payload: dict,
                   headers: dict | None = None, first_deadline: float | None = None,
                   one_line: bool = False, prov: ol.Provider | None = None) -> None:
        """POST a streaming chat completion and push its content deltas to the job.
        Online requests (prov given) raise online.UpstreamError (fallback-able while nothing was pushed)."""
        online = prov is not None
        name = prov.label if prov else "mlx_lm.server"
        muted, finish, got_data = False, None, False
        try:
            async with asyncio.timeout(first_deadline) as tmo:
                async with client.stream("POST", path, json=payload, headers=headers) as r:
                    if r.status_code != 200:
                        body = (await r.aread()).decode("utf-8", "replace")[:4000]   # Google puts "limit: 0" ~600 chars in
                        if online:
                            raise ol.error_for_status(prov.info.id, r.status_code, body,
                                                      r.headers.get("retry-after"))
                        raise RuntimeError(f"mlx_lm.server HTTP {r.status_code}: {body[:300]}")
                    async for line in r.aiter_lines():
                        if not line.startswith("data: "):
                            continue                  # SSE comments: ": keep-alive", ": OPENROUTER PROCESSING"
                        if not got_data:
                            got_data = True
                            tmo.reschedule(None)      # the deadline only covers the start
                        data = line[6:].strip()
                        if data == "[DONE]":
                            break
                        obj = json.loads(data)
                        if isinstance(obj, list):     # Google sends errors as a one-element list
                            obj = obj[0] if obj and isinstance(obj[0], dict) else {}
                        if obj.get("usage"):
                            job.usage = obj["usage"]
                        if online and obj.get("error"):   # mid-stream error (HTTP status already 200)
                            err = obj["error"] if isinstance(obj["error"], dict) else {"message": obj["error"]}
                            msg = str(err.get("message") or "error")[:160]
                            raise ol.UpstreamError(f"{name}: {msg}", 0 if job.chunks else 30, scope="model")
                        for ch in obj.get("choices", []):
                            finish = ch.get("finish_reason") or finish
                            delta = (ch.get("delta") or {}).get("content")
                            if not delta or muted:
                                continue
                            if one_line:              # emulate stop=["\n"] (not sent in thinking mode)
                                before = "".join(job.chunks)
                                text = before + delta
                                body = text.lstrip()
                                nl = body.find("\n")
                                if nl >= 0:
                                    muted = True      # keep reading: the last chunk carries the usage
                                    delta = text[len(before):len(text) - len(body) + nl]
                                    if not delta:
                                        continue
                            await self._push(job, delta)
        except TimeoutError:
            if online and tmo.expired():
                raise ol.UpstreamError(f"{name} sent nothing within {first_deadline:g} s", 30,
                                       scope="model") from None
            raise
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if online:
                raise ol.UpstreamError(f"offline (cannot reach {name})", None) from None
            raise
        except (httpx.RemoteProtocolError, httpx.ReadError) as e:
            if online and not got_data:
                raise _StaleConnection() from e
            if online:
                raise ol.UpstreamError(f"{name} connection failed ({type(e).__name__})", 0, scope="model") from None
            raise
        except httpx.HTTPError as e:
            if online:
                raise ol.UpstreamError(f"{name} request failed ({type(e).__name__})",
                                       0 if job.chunks else 30, scope="model") from None
            raise
        if online and not job.chunks:
            if finish == "length":
                raise ol.UpstreamError(f"{name} spent its token budget thinking", 0, scope="model")
            if finish == "insufficient_system_resource":
                raise ol.UpstreamError(f"{name} is out of capacity", 30, scope="model")
            if finish in ("content_filter", "safety", "SAFETY"):
                raise ol.UpstreamError(f"{name} blocked the answer (safety filter)", 0, scope="model")
            raise ol.UpstreamError(f"{name} returned no text ({finish or 'no finish reason'})", 0, scope="model")
