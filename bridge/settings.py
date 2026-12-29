"""User settings, saved in data/settings.json: which model answers, and the reasoning effort per task.

  engine  "local"  = Gemma 4 on this Mac (default; offline, nothing leaves the machine)
          "online" = the online model below whenever it is reachable, local Gemma otherwise
  model   a key of online.MODELS (DeepSeek, Google or OpenRouter); kept when switching to local
  effort  per task (gloss / translate / deep / compose): "none" (thinking off, or the model's lowest level),
          "low" or "high"
  web     true = rare words and names are also looked up in web dictionaries (bridge/web.py), whatever the engine;
          false = nothing is looked up online. BRIDGE_WEB=off overrides (tests/bench.py uses it)
  google_billing  "free" | "paid": whether the Gemini key's Google project has billing (cost estimates;
          set to "paid" automatically when a paid-only Gemini model answers)

The card's model menu sends {"engine": "local"} or {"engine": "online", "model": id}.
BRIDGE_ENGINE=local|online in the environment overrides the saved engine (tests/bench.py
forces local, so the offline benchmark never touches the network).
"""
from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path

from . import online

KINDS = ("gloss", "translate", "deep", "compose")
ENGINES = ("local", "online")
# Chosen from tests/eval_pedro_paramo.py runs (tests/DEEPSEEK_EVAL.md).
DEFAULTS = {"engine": "local", "model": "deepseek-flash",
            "effort": {"gloss": "none", "translate": "none", "deep": "none", "compose": "none"}, "google_billing": "free",
            "web": True}
BILLING = ("free", "paid")


class Settings:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.data = copy.deepcopy(DEFAULTS)
        try:
            self._merge(json.loads(self.path.read_text()))
        except (OSError, ValueError):
            pass

    @property
    def forced_engine(self) -> str:
        e = os.environ.get("BRIDGE_ENGINE", "").strip().lower()
        return e if e in ENGINES else ""

    @property
    def engine(self) -> str:
        return self.forced_engine or self.data["engine"]

    @property
    def model(self) -> str:
        return self.data["model"]

    def effort(self, kind: str) -> str:
        return self.data["effort"].get(kind, "none")

    @property
    def google_paid(self) -> bool:
        return self.data.get("google_billing") == "paid"

    @property
    def web(self) -> bool:
        return os.environ.get("BRIDGE_WEB", "").strip().lower() not in ("off", "0", "no") and bool(self.data.get("web"))

    def _merge(self, patch: dict) -> None:
        """Apply the valid parts of a settings patch; ignore anything else."""
        if not isinstance(patch, dict):
            return
        if patch.get("engine") in ENGINES:
            self.data["engine"] = patch["engine"]
        if patch.get("model") in online.MODELS:
            self.data["model"] = patch["model"]
        if isinstance(patch.get("web"), bool):
            self.data["web"] = patch["web"]
        if patch.get("google_billing") in BILLING:
            self.data["google_billing"] = patch["google_billing"]
        eff = patch.get("effort")
        if isinstance(eff, dict):
            for k, v in eff.items():
                if k in KINDS and v in online.EFFORTS:
                    self.data["effort"][k] = v

    def update(self, patch: dict) -> dict:
        with self._lock:
            self._merge(patch)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1))
            tmp.replace(self.path)
        return self.public()

    def public(self) -> dict:
        return {**copy.deepcopy(self.data), "engine": self.engine, "web": self.web, "saved_engine": self.data["engine"],
                "forced_engine": self.forced_engine or None}
