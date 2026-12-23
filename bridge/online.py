"""Optional online engines: DeepSeek, Google (Gemini API) and OpenRouter, all OpenAI-compatible.

Used only when the user picks an online model (the model menu on the card, or the bridge settings
page). The default is the local Gemma model, and then nothing leaves the machine. With an online
model the *bridge* (never the browser) sends the chat messages (clicked word, its sentence and
neighbouring sentences, book title, dictionary / glossary evidence) to that model's provider, and
falls back to local Gemma when the provider is unreachable, slow to start, out of credit, rate-
limited or rejects the key.

API keys: the environment variable, else the macOS Keychain item (the command prompts for the key,
so nothing lands in shell history):
    DeepSeek    DEEPSEEK_API_KEY     security add-generic-password -U -a "$USER" -s deepseek-api-key -w
    Google      GEMINI_API_KEY       security add-generic-password -U -a "$USER" -s gemini-api-key -w
    OpenRouter  OPENROUTER_API_KEY   security add-generic-password -U -a "$USER" -s openrouter-api-key -w
A key is sent only to its provider's URL; it is never logged, cached on disk or returned by an endpoint.
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

import httpx

from .store import usage_counts

log = logging.getLogger("bridge.online")

DEEPSEEK_URL = os.environ.get("DEEPSEEK_URL", "https://api.deepseek.com").rstrip("/")
GEMINI_URL = os.environ.get("GEMINI_URL", "https://generativelanguage.googleapis.com/v1beta/openai").rstrip("/")
OPENROUTER_URL = os.environ.get("OPENROUTER_URL", "https://openrouter.ai/api/v1").rstrip("/")
KEYCHAIN_SERVICE = os.environ.get("DEEPSEEK_KEYCHAIN_SERVICE", "deepseek-api-key")


@dataclass(frozen=True)
class ProviderInfo:
    id: str
    label: str
    url: str
    envs: tuple[str, ...]      # API key environment variables, first set one wins
    service: str               # macOS Keychain item (service name)
    where: str                 # where the text goes (settings page)
    keys_url: str              # where to create a key


PROVIDERS: dict[str, ProviderInfo] = {p.id: p for p in (
    ProviderInfo("deepseek", "DeepSeek", DEEPSEEK_URL, ("DEEPSEEK_API_KEY",), KEYCHAIN_SERVICE,
                 "api.deepseek.com (servers in China)", "https://platform.deepseek.com/api_keys"),
    ProviderInfo("google", "Google", GEMINI_URL, ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
                 os.environ.get("GEMINI_KEYCHAIN_SERVICE", "gemini-api-key"),
                 "generativelanguage.googleapis.com (Google AI Studio). On the free tier Google may use "
                 "prompts and answers to improve its products", "https://aistudio.google.com/apikey"),
    ProviderInfo("openrouter", "OpenRouter", OPENROUTER_URL, ("OPENROUTER_API_KEY",),
                 os.environ.get("OPENROUTER_KEYCHAIN_SERVICE", "openrouter-api-key"),
                 "openrouter.ai, which passes it on to the model's maker (Anthropic, OpenAI), only to "
                 "providers that do not store or train on prompts", "https://openrouter.ai/keys"),
)}

EFFORTS = ("none", "low", "high")       # the user's setting per task; "none" = thinking off (or lowest)


@dataclass(frozen=True)
class ModelInfo:
    id: str                    # settings value, cache-key part and the model name sent to the provider
    provider: str
    label: str
    version: str               # what it is (settings page)
    hit: float                 # USD per 1M input tokens served from the provider's cache (DeepSeek: peak)
    miss: float                # USD per 1M input tokens (DeepSeek: peak)
    out: float                 # USD per 1M output tokens, thinking included (DeepSeek: peak)
    tier: str = "paid"         # "free" = no charge on any key; "free-tier" = free on a key without billing
    think: tuple = (None, "low", "high")   # provider thinking level for effort none / low / high; None = off
    off: str | None = None     # Google: reasoning_effort that switches thinking off (else: omitted)
    temperature: bool = True   # send our temperature (Gemini 3+/4 and OpenAI reasoning models: default only)
    why: str = ""              # why it is on the menu (settings page)

    def think_for(self, effort: str) -> str | None:
        return self.think[EFFORTS.index(effort) if effort in EFFORTS else 0]

    def slow_start(self, effort: str) -> bool:
        """Real thinking before the first word ("minimal" is near-instant)."""
        return self.think_for(effort) not in (None, "none", "minimal")

    @property
    def thinking_optional(self) -> bool:
        return self.think[0] is None

    @property
    def short(self) -> str:
        """Menu text: label + price class."""
        tag = {"free": " · free", "free-tier": " · free tier"}.get(self.tier, "")
        if self.provider == "google" and self.tier == "paid":
            tag = " · paid"
        return self.label + tag


# Picked for this app (short glosses where the first word must come fast, literary translation,
# Mexican usage) from the providers' model lists and prices of 2026-12-21. Prices: DeepSeek
# api-docs.deepseek.com/quick_start/pricing (peak; off-peak half), Google aistudio.google.com/docs/pricing,
# OpenRouter openrouter.ai/api/v1/models (OpenRouter's usage block carries the real cost of each request).
MODELS: dict[str, ModelInfo] = {m.id: m for m in (
    ModelInfo("deepseek-flash", "deepseek", "DeepSeek Flash", "V4.1-Flash-1214", 0.006, 0.30, 1.20,
              why="best online result on Pedro Páramo (tests/DEEPSEEK_EVAL.md); about $0.10 per 1 000 glosses"),
    ModelInfo("deepseek-v4-pro", "deepseek", "DeepSeek V4 Pro", "V4-Pro-0813", 0.044, 1.32, 3.96,
              why="larger DeepSeek model, about 4x the price of Flash"),
    ModelInfo("gemini-3.1-flash-lite", "google", "Gemini 3.1 Flash-Lite", "May 2026, low-latency Gemini",
              0.025, 0.25, 1.50, tier="free-tier", think=(None, "low", "high"), off="none", temperature=False,
              why="fastest online model measured (first word 0.4 s with thinking off); free on a key without billing"),
    ModelInfo("gemini-helium", "google", "Gemini Helium", "Dec 2026, Google's newest fast model",
              0.075, 1.50, 7.50, tier="free-tier", think=("minimal", "low", "high"), temperature=False,
              why="strongest model on the free tier; launch demand made it slow on 2026-12-21 (first word ~8 s, "
                  "some 503s), so better for translations than for word clicks"),
    ModelInfo("gemma-4-26b-a4b-it", "google", "Gemma 4 26B", "open MoE model (4B active); free on the Gemini API",
              0.0, 0.0, 0.0, tier="free", think=(None, None, None), off="none",
              why="bigger sibling of the local Gemma 4 E4B, free on any Gemini key with no paid tier "
                  "(first word 0.9 s); thinking stays off (the API would put it in the answer)"),
    ModelInfo("gemini-4-neon", "google", "Gemini 4 Neon", "Nov 2026 frontier model, paid tier only",
              0.15, 3.00, 15.00, tier="paid", think=("low", "low", "high"), temperature=False,
              why="Google's strongest per-click model for hard passages; needs billing on the key's project; "
                  "thinking never fully off"),
    ModelInfo("anthropic/claude-haiku-5.5", "openrouter", "Claude Haiku 5.5", "Anthropic, Oct 2026, small and fast",
              0.01, 0.10, 0.50, think=(None, "low", "high"), temperature=False,
              why="fast (first word 0.8 s), cheap (about $0.19 per 1 000 glosses) and very good at Mexican "
                  "Spanish; thinking off"),
    ModelInfo("openai/gpt-6.1-terra", "openrouter", "GPT-6.1 Terra", "OpenAI, Oct 2026, mid-tier writing model",
              0.05, 1.00, 5.00, think=(None, "low", "high"), temperature=False,
              why="strong translator with thinking off, so it starts quickly; about $1 per 1 000 glosses"),
    ModelInfo("anthropic/claude-sonnet-5.6", "openrouter", "Claude Sonnet 5.6", "Anthropic, Dec 2026",
              0.10, 2.00, 10.00, think=("low", "low", "high"), temperature=False,
              why="best for literary translation and Deep explain; always thinks a little, so slower to start"),
)}

# Extra max_tokens for hidden thinking, by the provider's thinking level.
REASONING_ALLOWANCE = {None: 0, "none": 0, "minimal": 512, "low": 2048, "medium": 4096, "high": 8192}
FIRST_DATA_DEADLINE_S = {"gloss": 8.0, "translate": 20.0, "deep": 20.0}


def first_deadline(kind: str, thinking: bool) -> float:
    """Seconds to wait for the first token before falling back to local Gemma."""
    return FIRST_DATA_DEADLINE_S.get(kind, 20.0) * (2 if thinking else 1)


def is_peak(t: float | None = None) -> bool:
    """DeepSeek's peak hours: Mon-Fri 01:00-04:00 and 06:00-10:00 UTC (Chinese public holidays,
    which are off-peak, are not modelled, so weekday estimates err on the high side)."""
    d = datetime.fromtimestamp(time.time() if t is None else t, timezone.utc)
    if d.weekday() >= 5:
        return False
    h = d.hour + d.minute / 60
    return 1 <= h < 4 or 6 <= h < 10


def cost_usd(model: str, usage: dict | None, t: float | None = None, google_paid: bool = False) -> float:
    """Cost of one request from its usage block. OpenRouter reports the cost itself; Gemini models
    on the free tier (a key without billing) and Gemma on the Gemini API cost nothing."""
    m = MODELS.get(model)
    if not m or not usage:
        return 0.0
    if m.provider == "openrouter" and usage.get("cost") is not None:
        try:
            return float(usage["cost"])
        except (TypeError, ValueError):
            pass
    if m.tier == "free" or (m.tier == "free-tier" and not google_paid):
        return 0.0
    hit, miss, out, _ = usage_counts(usage)
    factor = (1.0 if is_peak(t) else 0.5) if m.provider == "deepseek" else 1.0
    return factor * (hit * m.hit + miss * m.miss + out * m.out) / 1e6


def price_line(model: str, google_paid: bool = False) -> str:
    m = MODELS.get(model)
    if not m:
        return ""
    if m.provider == "deepseek":
        return (f"${m.miss / 2:g} in / ${m.out / 2:g} out per 1M tokens off-peak "
                f"(${m.miss:g} / ${m.out:g} peak; cached input ${m.hit / 2:g})")
    if m.tier == "free":
        return "free of charge on any Gemini API key (rate-limited; Google may use the prompts)"
    paid = f"${m.miss:g} in / ${m.out:g} out per 1M tokens (cached input ${m.hit:g})"
    if m.tier == "free-tier":
        return (f"billed: {paid}" if google_paid else
                f"free on a key without billing (rate-limited; Google may use the prompts); billed: {paid}")
    if m.provider == "google":
        return f"{paid}; needs billing on the key's Google project"
    return paid


class UpstreamError(Exception):
    """An online provider's failure. hold: seconds to route straight to the local model afterwards
    (None = network failure: 60 s, doubling up to 10 min; 0 = this request only). scope: "provider"
    (key, credit, network: every model of the provider) or "model" (rate limit, overload, no access)."""

    def __init__(self, reason: str, hold: float | None = 0.0, status: int = 0, scope: str = "provider",
                 forget_key: bool = False):
        super().__init__(reason)
        self.reason, self.hold, self.status, self.scope, self.forget_key = reason, hold, status, scope, forget_key


def _retry_delay(retry_after: str | None, body: str) -> float | None:
    """Seconds from a Retry-After header or Google's RetryInfo ("retryDelay": "41s")."""
    try:
        if retry_after:
            return float(retry_after)
    except ValueError:
        pass
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body)
    return float(m.group(1)) if m else None


def error_for_status(provider: str, status: int, body: str, retry_after: str | None = None) -> UpstreamError:
    p = PROVIDERS[provider].label if provider in PROVIDERS else provider
    low = body.lower()
    if status == 401 or (provider == "google" and status == 400 and
                         ("api key not valid" in low or "api_key_invalid" in low)):
        return UpstreamError(f"{p} rejected the API key", 600, status, forget_key=True)
    if status == 402:
        what = {"deepseek": "DeepSeek balance is empty", "openrouter": "OpenRouter credits are used up"}
        return UpstreamError(what.get(provider, f"{p}: payment required"), 1800, status)
    if status == 403:
        if provider == "google":
            return UpstreamError("Google refused the key (restricted key, or the Gemini API is not enabled "
                                 "for its project)", 600, status)
        if provider == "openrouter" and ("limit" in low or "budget" in low):
            return UpstreamError("OpenRouter: this key's spending limit is reached", 1800, status)
        return UpstreamError(f"{p} refused the request (HTTP 403)", 0, status, "model")
    if status == 404:
        return UpstreamError(f"{p} does not offer this model to this key", 3600, status, "model")
    if status == 429:
        if provider == "google" and "limit: 0" in low:
            return UpstreamError("this Gemini model needs billing on the key's Google project", 3600, status, "model")
        delay = _retry_delay(retry_after, body)
        quota = " (free-tier quota)" if provider == "google" and "free_tier" in low else ""
        return UpstreamError(f"{p} rate limit reached{quota}", min(3600.0, max(10.0, delay or 20.0)), status, "model")
    if status == 408:
        return UpstreamError(f"{p} timed out", 30, status, "model")
    if provider == "openrouter" and status in (502, 503):
        return UpstreamError("OpenRouter: no provider can serve this model right now", 30, status, "model")
    if status >= 500:
        return UpstreamError(f"{p} server error {status}", 30, status, "model")
    return UpstreamError(f"{p} HTTP {status}: {body[:200]}", 0, status, "model")   # our request's fault


def chat_payload(m: ModelInfo, effort: str, messages: list[dict], max_tokens: int, temperature: float,
                 stop: list[str] | None) -> tuple[dict, bool]:
    """Streaming chat-completion body for model m. Second value: apply stop=["\\n"] client-side (it is
    sent only to DeepSeek with thinking off: Anthropic rejects whitespace stop sequences, and with
    hidden thinking a stop could end the answer before it starts)."""
    level = m.think_for(effort)
    p: dict = {"model": m.id, "messages": messages, "stream": True,
               "max_tokens": max_tokens + REASONING_ALLOWANCE.get(level, 2048)}
    if m.provider == "deepseek":
        p["stream_options"] = {"include_usage": True}
        if level:
            p["thinking"] = {"type": "enabled"}
            p["reasoning_effort"] = level
            return p, bool(stop)
        p["thinking"] = {"type": "disabled"}
        p["temperature"] = temperature
        if stop:
            p["stop"] = stop
        return p, False
    if m.temperature:
        p["temperature"] = temperature
    if m.provider == "google":
        p["stream_options"] = {"include_usage": True}
        if level or m.off:
            p["reasoning_effort"] = level or m.off
    elif m.provider == "openrouter":                      # usage (with cost) is always sent at the end
        p["reasoning"] = {"effort": level or "none", "exclude": True}
        p["provider"] = {"sort": "latency", "data_collection": "deny"}
    return p, bool(stop)


class KeySource:
    """An API key from the environment, else the Keychain item. Cached in memory; while missing it is
    looked up again at most every 30 s, so adding the key takes effect without restarting."""

    def __init__(self, envs: tuple[str, ...] = ("DEEPSEEK_API_KEY",), service: str = KEYCHAIN_SERVICE):
        self.envs, self.service = envs, service
        self._key: str | None = None
        self.source = ""
        self._next_try = 0.0

    @property
    def cached(self) -> bool:
        """Whether a key was found (no lookup: safe on the card's hot path)."""
        return self._key is not None

    def get(self) -> str | None:
        if self._key:
            return self._key
        now = time.monotonic()
        if now < self._next_try:
            return None
        self._next_try = now + 30
        for env in self.envs:
            k = os.environ.get(env, "").strip()
            if k:
                self._key, self.source = k, f"environment ({env})"
                return k
        try:
            r = subprocess.run(["/usr/bin/security", "find-generic-password", "-s", self.service, "-w"],
                               capture_output=True, text=True, timeout=5)
            k = r.stdout.strip() if r.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            k = ""
        if k:
            self._key, self.source = k, f"macOS Keychain ({self.service})"
        return self._key

    def forget(self) -> None:
        """After a 401: drop the cached key so a replaced key is picked up."""
        self._key, self.source, self._next_try = None, "", 0.0


@dataclass
class Health:
    """Circuit breaker: after a failure, requests go straight to the local model for a while
    instead of each click waiting on a timeout."""
    ok_at: float = 0.0
    fail_at: float = 0.0
    down_until: float = 0.0
    reason: str = ""
    streak: int = 0

    def ok(self) -> None:
        self.ok_at, self.down_until, self.reason, self.streak = time.time(), 0.0, "", 0

    def fail(self, reason: str, hold: float | None) -> None:
        self.fail_at, self.reason = time.time(), reason
        self.streak += 1
        if hold is None:
            hold = min(600.0, 60.0 * 2 ** (self.streak - 1))
        if hold > 0:
            self.down_until = max(self.down_until, self.fail_at + hold)

    @property
    def available(self) -> bool:
        return time.time() >= self.down_until

    def snapshot(self) -> dict:
        now = time.time()
        return {"available": self.available, "reason": self.reason,
                "last_ok_s_ago": round(now - self.ok_at) if self.ok_at else None,
                "last_fail_s_ago": round(now - self.fail_at) if self.fail_at else None,
                "retry_in_s": max(0, round(self.down_until - now))}


@dataclass
class Provider:
    info: ProviderInfo
    keys: KeySource = None                                    # type: ignore[assignment]
    health: Health = field(default_factory=Health)            # key, credit, network
    model_health: dict[str, Health] = field(default_factory=dict)   # rate limits, overload, no access
    balance: dict | None = None                               # last check's raw answer (DeepSeek balance)
    lines: list[str] = field(default_factory=list)            # last check, for the settings page
    available_models: set[str] | None = None                  # Google: models this key can call
    probe_started: float = 0.0
    client: httpx.AsyncClient = None                          # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.keys = KeySource(self.info.envs, self.info.service)
        self.client = httpx.AsyncClient(
            base_url=self.info.url,
            timeout=httpx.Timeout(connect=4.0, read=60.0, write=10.0, pool=5.0),
            # keep the TLS connection between clicks (httpx's default expiry is 5 s)
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4, keepalive_expiry=90.0),
            trust_env=False, headers={"User-Agent": "spanish-bridge"})

    @property
    def label(self) -> str:
        return self.info.label

    def headers(self) -> dict | None:
        k = self.keys.get()
        return {"Authorization": f"Bearer {k}"} if k else None

    @property
    def has_key(self) -> bool:
        return self.keys.get() is not None

    def mh(self, model: str) -> Health:
        return self.model_health.setdefault(model, Health())

    def unavailable_reason(self, model: str) -> str:
        if not self.has_key:
            return f"no {self.label} API key"
        if not self.health.available:
            return self.health.reason or f"{self.label} unavailable"
        h = self.model_health.get(model)
        return (h.reason or "unavailable") if h and not h.available else ""

    def fail(self, e: UpstreamError, model: str) -> None:
        if e.forget_key:
            self.keys.forget()
        (self.health if e.scope == "provider" else self.mh(model)).fail(e.reason, e.hold)

    def ok(self, model: str) -> None:
        self.health.ok()
        self.mh(model).ok()

    async def check(self) -> dict:
        """Free call that verifies the network and the key: DeepSeek GET /user/balance, Google GET
        /models (which models this key can call), OpenRouter GET /key (+ /credits when allowed)."""
        h = self.headers()
        if not h:
            return {"ok": False, "reason": f"no {self.label} API key"}
        path = {"deepseek": "/user/balance", "google": "/models", "openrouter": "/key"}[self.info.id]
        t0 = time.perf_counter()
        try:
            r = await self.client.get(path, headers=h, timeout=8.0)
        except httpx.HTTPError as e:
            self.health.fail(f"offline (no connection to {self.info.url.split('//')[-1].split('/')[0]})", None)
            log.info("%s check failed: %s", self.label, type(e).__name__)
            return {"ok": False, "reason": self.health.reason}
        ms = round((time.perf_counter() - t0) * 1000)
        if r.status_code != 200:
            err = error_for_status(self.info.id, r.status_code, r.text, r.headers.get("retry-after"))
            if err.forget_key:
                self.keys.forget()
            self.health.fail(err.reason, err.hold if err.hold else 30)
            return {"ok": False, "reason": err.reason, "ms": ms}
        try:
            data = r.json()
        except ValueError:
            data = None
        await self._summarize(data, h)
        self.health.ok()
        return {"ok": True, "ms": ms, "balance": self.balance, "lines": self.lines}

    async def _summarize(self, data, headers: dict) -> None:
        if self.info.id == "deepseek":
            self.balance = data
            b = (data or {}).get("balance_infos") or []
            amounts = ", ".join(f"{x.get('total_balance')} {x.get('currency')}" for x in b)
            self.lines = [f"Balance: {amounts}"] if b else []
        elif self.info.id == "google":
            ids = {str(m.get("id", "")).removeprefix("models/") for m in (data or {}).get("data", [])}
            self.available_models = ids or None
            mine = [m for m in MODELS.values() if m.provider == "google"]
            missing = [m.label for m in mine if ids and m.id not in ids]
            self.lines = [f"{len(ids)} models available to this key"
                          + (f"; not listed: {', '.join(missing)}" if missing else "")]
        elif self.info.id == "openrouter":
            d = (data or {}).get("data") or {}
            ln = [f"Key usage: ${float(d.get('usage') or 0):.4f} all time, ${float(d.get('usage_daily') or 0):.4f} today"]
            if d.get("limit") is not None:
                ln.append(f"Key limit: ${float(d.get('limit_remaining') or 0):.2f} left of ${float(d['limit']):.2f}")
            if d.get("is_free_tier"):
                ln.append("Free-tier account (no credits bought): paid models need credits")
            try:                                  # account balance: only for keys allowed to read it
                c = await self.client.get("/credits", headers=headers, timeout=8.0)
                if c.status_code == 200:
                    cd = c.json().get("data") or {}
                    ln.append(f"Credits left: ${float(cd.get('total_credits') or 0) - float(cd.get('total_usage') or 0):.2f}")
            except (httpx.HTTPError, ValueError, TypeError):
                pass
            self.lines = ln

    def status(self) -> dict:
        unavailable = {m: h.snapshot() for m, h in self.model_health.items() if not h.available}
        st = {"id": self.info.id, "label": self.label, "url": self.info.url,
              "key": self.keys.source if self.keys.cached else None, "envs": list(self.info.envs),
              "keychain_service": self.info.service, "keys_url": self.info.keys_url, "where": self.info.where,
              "health": self.health.snapshot(), "models": unavailable, "lines": self.lines, "balance": self.balance}
        if self.info.id == "deepseek":
            st["peak_now"] = is_peak()
        return st


class Online:
    """All online providers. Nothing here opens a connection until an online model is selected."""

    def __init__(self) -> None:
        self.providers: dict[str, Provider] = {pid: Provider(info) for pid, info in PROVIDERS.items()}
        self.google_paid = False                        # billing on the Gemini key's project (settings)
        self.on_google_billing: Callable[[], None] | None = None

    def provider(self, model: str) -> Provider:
        return self.providers[MODELS[model].provider]

    def refresh_keys(self) -> None:
        """Look up missing keys (blocking: Keychain via /usr/bin/security). Run in a thread."""
        for p in self.providers.values():
            p.keys.get()

    def keyed(self) -> set[str]:
        """Providers whose key is known (no lookup)."""
        return {pid for pid, p in self.providers.items() if p.keys.cached}

    def unavailable_reason(self, model: str) -> str:
        """Why a request to this model would go to the local model right now ("" = it would not)."""
        if model not in MODELS:
            return f"unknown online model {model!r}"
        return self.provider(model).unavailable_reason(model)

    def cost(self, model: str, usage: dict | None) -> float:
        return cost_usd(model, usage, google_paid=self.google_paid)

    def saw_billing(self, model: str) -> None:
        """A paid-only Gemini model answered, so the key's project has billing: Gemini costs count."""
        m = MODELS.get(model)
        if m and m.provider == "google" and m.tier == "paid" and not self.google_paid:
            self.google_paid = True
            if self.on_google_billing:
                self.on_google_billing()

    async def check(self, provider: str) -> dict:
        return await self.providers[provider].check()

    def status(self) -> dict:
        return {pid: p.status() for pid, p in self.providers.items()}

    async def close(self) -> None:
        for p in self.providers.values():
            await p.client.aclose()
