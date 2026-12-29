"""One-command launcher: mlx_lm.server + Spanish bridge + LUTE.

  ./start.sh            start everything, wait for health checks, print the LUTE URL
  Ctrl+C                stop all three (SIGTERM, then SIGKILL after a grace period)

Each child runs in its own process group and also exits on its own if this
supervisor dies (orphan guard), so no process keeps the model in RAM.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
PY = sys.executable

MODEL = os.environ.get("MLX_MODEL", "mlx-community/gemma-4-E4B-it-qat-4bit")
MLX_PORT = int(os.environ.get("MLX_PORT", 8080))
BRIDGE_PORT = int(os.environ.get("BRIDGE_PORT", 8765))
LUTE_PORT = int(os.environ.get("LUTE_PORT", 5001))
PROMPT_CACHE_BYTES = int(os.environ.get("MLX_PROMPT_CACHE_BYTES", 1 << 30))   # 1 GiB cap on KV caches
PROMPT_CACHE_SIZE = int(os.environ.get("MLX_PROMPT_CACHE_SIZE", 16))
ADAPTER = os.environ.get("MLX_ADAPTER", "")      # LoRA adapter dir (tools/train_lora.py), e.g. adapters/gemma4-mx

OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "TOKENIZERS_PARALLELISM": "false",
    "PYTHONUNBUFFERED": "1", "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
}

procs: list[tuple[str, subprocess.Popen]] = []
_stopping = False


def say(msg: str) -> None:
    print(msg, flush=True)


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def who_listens(port: int) -> str:
    try:
        pids = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
                              capture_output=True, text=True, timeout=5).stdout.split()
        out = []
        for pid in pids:
            cmd = subprocess.run(["ps", "-o", "command=", "-p", pid], capture_output=True, text=True).stdout.strip()
            out.append(f"pid {pid}: {cmd[:110]}")
        return "; ".join(out) or "unknown process"
    except (OSError, subprocess.SubprocessError):
        return "unknown process"


def http_get(url: str, timeout: float = 2.0) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "spanish-supervisor"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as r:
        return r.status, r.read()


def http_post(url: str, timeout: float = 120.0) -> dict:
    req = urllib.request.Request(url, data=b"", method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def start(name: str, cmd: list[str], env: dict) -> subprocess.Popen:
    LOGS.mkdir(exist_ok=True)
    log = open(LOGS / f"{name}.log", "ab", buffering=0)
    log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start: {' '.join(cmd)}\n".encode())
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    procs.append((name, p))
    return p


def wait_ready(name: str, p: subprocess.Popen, url: str, timeout: float) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            raise RuntimeError(f"{name} exited with code {p.returncode}; see logs/{name}.log")
        try:
            status, _ = http_get(url, timeout=1.5)
            if status == 200:
                return time.time() - t0
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        time.sleep(0.25)
    raise RuntimeError(f"{name} not ready after {timeout:.0f}s; see logs/{name}.log")


def footprint_mb(pid: int) -> float | None:
    try:
        out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            if "Footprint:" in line:
                val, unit = line.split("Footprint:")[1].split()[:2]
                return float(val) * (1024 if unit.startswith("GB") else 1)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    return None


def shutdown(code: int = 0) -> None:
    global _stopping
    if _stopping:
        return
    _stopping = True
    say("\nStopping…")
    for name, p in reversed(procs):
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):      # already gone (macOS: EPERM for a zombie)
                pass
    deadline = time.time() + 8
    for name, p in reversed(procs):
        try:
            p.wait(timeout=max(0.1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            say(f"  {name} did not stop in time, killing")
    for name, p in procs:
        try:
            os.killpg(p.pid, signal.SIGKILL)      # also catches any grandchildren
        except (ProcessLookupError, PermissionError):      # already gone (macOS: EPERM for a zombie)
            pass
        try:
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    left = [n for n, p in procs if p.poll() is None]
    say("  all processes stopped." if not left else f"  WARNING: still running: {left}")
    sys.exit(code)


def main() -> None:
    ap = argparse.ArgumentParser(description="Start mlx_lm.server + Spanish bridge + LUTE.")
    ap.add_argument("--no-lute", action="store_true", help="start only the model server and the bridge")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--allow-online", action="store_true", help="don't send LUTE's offline CSP header")
    args = ap.parse_args()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: shutdown(0))

    wanted = [("mlx_lm.server", MLX_PORT), ("bridge", BRIDGE_PORT)] + ([] if args.no_lute else [("LUTE", LUTE_PORT)])
    busy = [(n, port) for n, port in wanted if port_in_use(port)]
    if busy:
        for n, port in busy:
            say(f"Port {port} (for {n}) is already in use by {who_listens(port)}")
        say("Stop those processes first (or set MLX_PORT / BRIDGE_PORT / LUTE_PORT).")
        sys.exit(1)

    env = {**os.environ, **OFFLINE_ENV, "SPANISH_SUPERVISOR_PID": str(os.getpid()),
           "MLX_URL": f"http://127.0.0.1:{MLX_PORT}", "MLX_MODEL": MODEL,
           "LUTE_ORIGINS": f"http://localhost:{LUTE_PORT} http://127.0.0.1:{LUTE_PORT}",
           "BRIDGE_URL": f"http://127.0.0.1:{BRIDGE_PORT}"}
    t_all = time.time()
    say(f"Starting. Logs in {LOGS}/")

    mlx = start("mlx", [PY, str(ROOT / "mlx_runner.py"), "--model", MODEL, "--host", "127.0.0.1",
                        "--port", str(MLX_PORT), "--chat-template-args", '{"enable_thinking": false}',
                        "--prompt-cache-size", str(PROMPT_CACHE_SIZE),
                        "--prompt-cache-bytes", str(PROMPT_CACHE_BYTES), "--log-level", "WARNING",
                        *(["--adapter-path", ADAPTER] if ADAPTER else [])], env)
    if ADAPTER:
        say(f"  LoRA adapter: {ADAPTER}")
    bridge = start("bridge", [PY, "-m", "uvicorn", "spanish_bridge:app", "--host", "127.0.0.1",
                              "--port", str(BRIDGE_PORT), "--no-access-log", "--log-level", "warning"], env)
    lute = None
    if not args.no_lute:
        lute = start("lute", [PY, str(ROOT / "lute_launcher.py"), "--port", str(LUTE_PORT),
                              "--bridge", env["BRIDGE_URL"]] + (["--allow-online"] if args.allow_online else []), env)

    try:
        tb = wait_ready("bridge", bridge, f"http://127.0.0.1:{BRIDGE_PORT}/health", 60)
        say(f"  ✓ bridge          http://127.0.0.1:{BRIDGE_PORT}   ({tb:.1f}s)")
        if lute:
            tl = wait_ready("lute", lute, f"http://127.0.0.1:{LUTE_PORT}/", 90)
            say(f"  ✓ LUTE            http://localhost:{LUTE_PORT}   ({tl:.1f}s)")
        tm = wait_ready("mlx", mlx, f"http://127.0.0.1:{MLX_PORT}/health", 300)
        say(f"  ✓ mlx_lm.server   http://127.0.0.1:{MLX_PORT}   ({tm:.1f}s, {MODEL})")
        if not args.no_warmup:
            t0 = time.time()
            res = http_post(f"http://127.0.0.1:{BRIDGE_PORT}/api/warmup", timeout=180)
            kv = [w.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
                  for w in res.get("warmup", [])][1::2]
            say(f"  ✓ warm-up         {time.time() - t0:.1f}s (model loaded; KV-cached system prefixes: {kv} tokens)")
            if res.get("engine") == "online":
                o = res.get("online") or {}
                say(f"  ✓ engine          online: DeepSeek reachable ({o.get('ms')} ms); local Gemma is the fallback"
                    if o.get("ok") else
                    f"  ! engine          online, but {o.get('reason')}: local Gemma answers until DeepSeek is reachable")
            else:
                say("  ✓ engine          Gemma on this Mac; switch on the card or at "
                    f"http://127.0.0.1:{BRIDGE_PORT}/")
            if res.get("web"):
                say("  ✓ web dictionaries  on: rare words and names are looked up online, single words only "
                    f"(off: http://127.0.0.1:{BRIDGE_PORT}/)")
            if not res.get("expressions"):
                say("  ! expression index missing: run .venv/bin/python tools/build_web_glossary.py once (needs internet)")
    except (RuntimeError, urllib.error.URLError, OSError) as e:
        say(f"ERROR: {e}")
        shutdown(1)

    mem = {n: footprint_mb(p.pid) for n, p in procs}
    total = sum(v for v in mem.values() if v)
    say("  memory: " + ", ".join(f"{n} {v / 1024:.2f} GB" if v and v > 1024 else f"{n} {v:.0f} MB"
                                 for n, v in mem.items() if v) + f"  (total {total / 1024:.1f} GB)")
    say(f"\nReady in {time.time() - t_all:.0f}s.  Open LUTE:  http://localhost:{LUTE_PORT}"
        if lute else f"\nReady in {time.time() - t_all:.0f}s.")
    say("Press Ctrl+C to stop everything.\n")

    while True:
        time.sleep(1)
        for name, p in procs:
            if p.poll() is not None and not _stopping:
                say(f"{name} exited unexpectedly (code {p.returncode}); see logs/{name}.log")
                shutdown(1)


if __name__ == "__main__":
    main()
