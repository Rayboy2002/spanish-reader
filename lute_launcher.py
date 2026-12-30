"""Run LUTE v3 with the Spanish-bridge integration, without modifying LUTE.

Equivalent to `python -m lute.main --local`, plus:
  * injects /bridge-ext/lute_bridge.js into the reading page (adds sentence context
    to bridge dictionary URLs, see bridge/static/lute_bridge.js);
  * adds the Write page (/write, bridge/templates/write.html, built on LUTE's base.html so it follows
    LUTE's layout and theme) and links to it in LUTE's top menu and reading menu;
  * sends a Content-Security-Policy on LUTE pages that blocks any browser request to
    non-local hosts (offline guarantee; disable with --allow-online);
  * binds to 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
from pathlib import Path

from flask import Blueprint, render_template, request, send_from_directory
from waitress import serve

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "bridge" / "static"
TEMPLATES = ROOT / "bridge" / "templates"
CONFIG = ROOT / "lute_config.yml"
READ_ENDPOINTS = {"read.read", "read.read_page"}
# Where the "Write" link goes: before "About" in the top menu, before "Next theme" in the reading menu.
# If LUTE changes these menus the link is just missing (the page is also linked from the bridge's settings).
# From a book it opens in a new tab, like LUTE's own "Keyboard shortcuts" there.
TOP_MENU = re.compile(rb'(?=<div class="menu-item">\s*<span id="menu_about">)')
READING_MENU = re.compile(rb'(?=<li>\s*<a id="next_theme")')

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
    link = 'href="/write" title="Check a Spanish sentence you wrote"'
    top_link = f'<div class="menu-item"><span><a class="home-link" {link}>Write</a></span></div>\n      '.encode()
    reading_link = f'<li><a class="reading-menu-item" {link} target="_blank">Write in Spanish</a></li>\n  '.encode()
    pages = Blueprint("bridge_pages", __name__, template_folder=str(TEMPLATES))

    @pages.route("/write")
    def write():
        version = max(int((STATIC / f).stat().st_mtime) for f in ("write.css", "write.js", "card.js"))
        return render_template("write.html", bridge=bridge, version=version)

    app.register_blueprint(pages)

    @app.route("/bridge-ext/<path:name>")
    def bridge_ext(name):
        return send_from_directory(STATIC, name, max_age=0)

    @app.after_request
    def integrate(resp):
        if resp.mimetype != "text/html":
            return resp
        if not allow_online:
            resp.headers["Content-Security-Policy"] = policy
        if resp.direct_passthrough:
            return resp
        body = resp.get_data()
        linked = READING_MENU.sub(reading_link, TOP_MENU.sub(top_link, body, count=1), count=1)
        if linked != body:
            body = linked
            resp.set_data(body)
        if request.endpoint in READ_ENDPOINTS:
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
