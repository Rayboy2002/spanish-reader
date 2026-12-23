"""Run LUTE v3 with the Spanish-bridge integration, without modifying LUTE.

Equivalent to `python -m lute.main --local`, plus:
  * injects /bridge-ext/lute_bridge.js into the reading page (adds sentence context
    to bridge dictionary URLs, see bridge/static/lute_bridge.js);
  * sends a Content-Security-Policy on LUTE pages that blocks any browser request to
    non-local hosts (offline guarantee; disable with --allow-online);
  * binds to 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from flask import request, send_from_directory
from waitress import serve

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "bridge" / "static"
CONFIG = ROOT / "lute_config.yml"
READ_ENDPOINTS = {"read.read", "read.read_page"}

logging.getLogger("waitress.queue").setLevel(logging.ERROR)
logging.getLogger("natto").setLevel(logging.CRITICAL)


def csp(bridge: str) -> str:
    local = f"{bridge} http://127.0.0.1:8765 http://localhost:8765"
    return ("default-src 'self'; script-src 'self' 'unsafe-inline' 'unsafe-eval'; "
            "style-src 'self' 'unsafe-inline'; font-src 'self' data:; "
            f"img-src 'self' data: blob: {local}; media-src 'self' blob:; "
            f"connect-src 'self' {local}; frame-src 'self' {local}; "
            "form-action 'self'; base-uri 'self'")


def build_app(bridge: str, allow_online: bool = False):
    from lute.app_factory import create_app, data_initialization
    from lute.db import db

    app = create_app(str(CONFIG), output_func=lambda s: print(f"  {s}", flush=True))
    with app.app_context():
        data_initialization(db.session, lambda s: print(f"  {s}", flush=True))

    js = STATIC / "lute_bridge.js"
    policy = csp(bridge)

    @app.route("/bridge-ext/<path:name>")
    def bridge_ext(name):
        return send_from_directory(STATIC, name, max_age=0)

    @app.after_request
    def integrate(resp):
        if resp.mimetype != "text/html":
            return resp
        if not allow_online:
            resp.headers["Content-Security-Policy"] = policy
        if request.endpoint in READ_ENDPOINTS and not resp.direct_passthrough:
            body = resp.get_data()
            i = body.rfind(b"</body>")
            if i != -1:
                tag = (f'<script>window.__SPANISH_BRIDGE__={json.dumps(bridge)};</script>'
                       f'<script src="/bridge-ext/lute_bridge.js?v={int(js.stat().st_mtime)}"></script>\n')
                resp.set_data(body[:i] + tag.encode() + body[i:])
        return resp

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=int(os.environ.get("LUTE_PORT", 5001)))
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to allow other devices on your LAN")
    ap.add_argument("--bridge", default=os.environ.get("BRIDGE_URL", "http://127.0.0.1:8765"))
    ap.add_argument("--allow-online", action="store_true", help="do not send the offline CSP header")
    args = ap.parse_args()

    from bridge.orphan_guard import start_orphan_guard
    start_orphan_guard()
    app = build_app(args.bridge, args.allow_online)
    print(f"  LUTE ready on http://{'localhost' if args.host == '127.0.0.1' else args.host}:{args.port}", flush=True)
    serve(app, host=args.host, port=args.port, threads=8, ident="lute")


if __name__ == "__main__":
    main()
