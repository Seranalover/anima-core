"""独立本地 HTTP Web 控制台（零外部依赖，复用同一份 workbench.html）。"""

from __future__ import annotations

import argparse
import hmac
import html as html_lib
import json
import os
import secrets
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .engine import AnimaEngine
from .workbench import _serialize_persona, handle_workbench_action

UI_HTML_PATH = Path(__file__).resolve().parent / "ui" / "workbench.html"
MAX_BODY_BYTES = 30 * 1024 * 1024  # 30 MiB (supports up to 20 MiB base64 JSON payloads)
MAX_UPLOAD_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MiB raw binary upload limit
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def get_workbench_html() -> str:
    override = os.environ.get("ANIMA_WORKBENCH_HTML")
    target = Path(override) if override else UI_HTML_PATH
    return target.read_text(encoding="utf-8")


def _extract_hostname(host_header: str) -> str:
    raw = host_header.strip()
    if not raw:
        return ""
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end].lower() if end != -1 else ""
    return raw.rsplit(":", 1)[0].lower()


def _inject_meta_token(html_text: str, token: str) -> str:
    meta = f'<meta name="anima-token" content="{html_lib.escape(token, quote=True)}">'
    if "</head>" in html_text:
        return html_text.replace("</head>", f"  {meta}\n</head>", 1)
    return meta + "\n" + html_text


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    engine: AnimaEngine | None = None,
    *,
    max_body_bytes: int = MAX_BODY_BYTES,
    allow_remote: bool = False,
    allow_loopback_frame: bool = False,
) -> ThreadingHTTPServer:
    bind_host_norm = host.strip().lower()
    if not allow_remote and bind_host_norm not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing to bind non-loopback host '{host}' without allow_remote=True"
        )
    shared_engine = engine or AnimaEngine()
    auth_token = secrets.token_urlsafe(24)
    allowed_hosts = set(_LOOPBACK_HOSTS) if bind_host_norm in _LOOPBACK_HOSTS else {bind_host_norm, *_LOOPBACK_HOSTS}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _is_valid_host(self) -> bool:
            host_hdr = self.headers.get("Host") or ""
            hostname = _extract_hostname(host_hdr)
            return bool(hostname) and hostname in allowed_hosts

        def _is_valid_origin(self) -> bool:
            server_port = self.server.server_address[1]  # type: ignore[index]
            for hdr_name in ("Origin", "Referer"):
                raw = (self.headers.get(hdr_name) or "").strip()
                if not raw:
                    continue
                if raw.lower() == "null":
                    return False
                parsed = urlparse(raw)
                if parsed.scheme not in ("http", "https"):
                    return False
                hostname = (parsed.hostname or "").lower()
                if hostname not in allowed_hosts:
                    return False
                if parsed.port is not None and parsed.port != server_port:
                    return False
            return True

        def _has_valid_token(self) -> bool:
            provided = (self.headers.get("X-Anima-Token") or "").strip()
            return bool(provided) and hmac.compare_digest(provided, auth_token)

        def _send_json(self, status: int, data: Any) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if not self._is_valid_host():
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Forbidden host"})
                return
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                html = _inject_meta_token(get_workbench_html(), auth_token).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                if allow_loopback_frame:
                    self.send_header(
                        "Content-Security-Policy",
                        "frame-ancestors 'self' http://127.0.0.1:* http://localhost:* dsh-app:",
                    )
                    self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
                else:
                    self.send_header("X-Frame-Options", "SAMEORIGIN")
                    self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "status": shared_engine.status_summary()})
                return
            if path == "/api/persona-image":
                query = parse_qs(urlparse(self.path).query)
                pid = (query.get("persona_id") or [""])[0].strip()
                kind = (query.get("kind") or [""])[0].strip()
                img_id = (query.get("image_id") or [""])[0].strip() or None
                resolved = shared_engine.resolve_persona_image_file(pid, kind, image_id=img_id)
                if resolved is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Image not found"})
                    return
                img_path, mime = resolved
                raw = img_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._is_valid_host():
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Forbidden host"})
                return
            if not self._is_valid_origin():
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Cross-origin request rejected"})
                return
            if not self._has_valid_token():
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Missing or invalid X-Anima-Token"})
                return
            parsed_url = urlparse(self.path)
            path = parsed_url.path
            if path == "/api/upload-persona-image":
                ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if not (ctype.startswith("image/") or ctype == "application/octet-stream"):
                    self._send_json(
                        HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                        {"ok": False, "error": "Content-Type must be image/* or application/octet-stream"},
                    )
                    return
                raw_len = (self.headers.get("Content-Length") or "0").strip()
                try:
                    length = int(raw_len)
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length"})
                    return
                if length <= 0:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Empty upload body"})
                    return
                if length > MAX_UPLOAD_IMAGE_BYTES:
                    self._send_json(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        {"ok": False, "error": "Image exceeds 20 MiB limit"},
                    )
                    return
                try:
                    query = parse_qs(parsed_url.query)
                    pid = (query.get("persona_id") or [""])[0].strip()
                    kind = (query.get("kind") or [""])[0].strip()
                    label = (query.get("label") or [""])[0].strip()
                    img_id = (query.get("image_id") or [""])[0].strip() or None
                    raw_bytes = self.rfile.read(length)
                    prof = shared_engine.save_persona_image(
                        pid,
                        kind,
                        raw_bytes=raw_bytes,
                        label=label,
                        image_id=img_id,
                    )
                    self._send_json(
                        HTTPStatus.OK,
                        {"ok": True, "data": {"ok": True, "persona": _serialize_persona(prof, shared_engine)}},
                    )
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return
            if path != "/api/call":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._send_json(
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                    {"ok": False, "error": "Content-Type must be application/json"},
                )
                return
            raw_len = (self.headers.get("Content-Length") or "0").strip()
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length"})
                return
            if length < 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Negative Content-Length"})
                return
            if length > max_body_bytes:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"ok": False, "error": f"Payload exceeds {max_body_bytes} bytes limit"},
                )
                return
            try:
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
    server.auth_token = auth_token  # type: ignore[attr-defined]
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Anima Core local Web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--allow-remote", action="store_true", help="Allow binding non-loopback host")
    parser.add_argument("--open", action="store_true", help="Open browser automatically")
    args = parser.parse_args()

    server = create_http_server(host=args.host, port=args.port, allow_remote=args.allow_remote)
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
