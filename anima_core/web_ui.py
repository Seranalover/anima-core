"""独立本地 HTTP Web 控制台（零外部依赖，复用同一份 workbench.html）。"""

from __future__ import annotations

import argparse
import json
import os
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .engine import AnimaEngine
from .workbench import handle_workbench_action

UI_HTML_PATH = Path(__file__).resolve().parent / "ui" / "workbench.html"


def get_workbench_html() -> str:
    override = os.environ.get("ANIMA_WORKBENCH_HTML")
    target = Path(override) if override else UI_HTML_PATH
    return target.read_text(encoding="utf-8")


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    engine: AnimaEngine | None = None,
) -> ThreadingHTTPServer:
    shared_engine = engine or AnimaEngine()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, data: Any) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                html = get_workbench_html().encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "status": shared_engine.status_summary()})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/api/call":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                req = json.loads(body)
                action = req.get("action") or ""
                payload = req.get("payload") or {}
                res = handle_workbench_action(shared_engine, action, payload)
                self._send_json(HTTPStatus.OK, {"ok": True, "data": res})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    server.anima_engine = shared_engine  # type: ignore[attr-defined]
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Anima Core local Web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open browser automatically")
    args = parser.parse_args()

    server = create_http_server(host=args.host, port=args.port)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}/"
    print(f"Anima Core Web UI listening at {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.anima_engine.close()  # type: ignore[attr-defined]


if __name__ == "__main__":
    main()
