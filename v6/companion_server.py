"""VisualOcean V6.2 — Lightweight Local Companion HTTP Server (for Pi / Codex CLI / Browser).

Serves the exact same `v6/ui/visualocean_app.html` sci-fi artistic console at `http://127.0.0.1:17890`
so terminal-based Harnesses (Pi, Codex CLI) get the exact same one-click service toggle, character
dropdown, 0..100% interference rheostat, and live sci-fi thinking graph as Antigravity & DSH.
"""

from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import sys
from threading import Lock
from typing import Any
from urllib.parse import urlsplit

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from v6.visualocean_v6_mcp import DEFAULT_APP_HTML_PATH, VisualOceanV62Service

SESSION_TOKEN_HEADER = "X-VisualOcean-Token"


def _inject_session_token(html: str, token: str) -> str:
    tag = f'<meta name="vo-session-token" content="{token}"/>'
    if "</head>" in html:
        return html.replace("</head>", f"  {tag}\n</head>", 1)
    return tag + "\n" + html


def _make_companion_handler(svc: VisualOceanV62Service, session_token: str) -> type[BaseHTTPRequestHandler]:
    control_lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _allowed_request(self, *, require_token: bool = False) -> bool:
            port = self.server.server_port
            allowed = {f"{h}:{port}" for h in ("127.0.0.1", "localhost")}
            if port == 80:
                allowed.update(("127.0.0.1", "localhost"))
            authority = self.headers.get("Host", "").lower()
            origin = self.headers.get("Origin")
            fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if authority not in allowed or (origin and origin != f"http://{authority}"):
                self._send_json(403, {"ok": False, "error": "invalid_origin"})
                return False
            if fetch_site and fetch_site not in ("same-origin", "none"):
                self._send_json(403, {"ok": False, "error": "cross_site_blocked"})
                return False
            if require_token:
                supplied = self.headers.get(SESSION_TOKEN_HEADER, "")
                if not hmac.compare_digest(supplied, session_token):
                    self._send_json(403, {"ok": False, "error": "invalid_session_token"})
                    return False
            return True

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path == "/api/state":
                if not self._allowed_request(require_token=True):
                    return
                self._send_json(200, svc.get_dashboard_snapshot())
                return
            if not self._allowed_request(require_token=False):
                return
            if path in ("/", "/index.html"):
                html_text = _inject_session_token(
                    DEFAULT_APP_HTML_PATH.read_text(encoding="utf-8"),
                    session_token,
                )
                html = html_text.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                    "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
                )
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            if not self._allowed_request(require_token=True):
                return
            if urlsplit(self.path).path != "/api/control":
                self._send_json(404, {"ok": False, "error": "not_found"})
                return
            if self.headers.get_content_type() != "application/json":
                self._send_json(415, {"ok": False, "error": "expected_json"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 <= n <= 65536:
                    self._send_json(413, {"ok": False, "error": "invalid_body_size"})
                    return
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                with control_lock:
                    res = svc.app_control(**body)
                self._send_json(200, res)
            except (ValueError, TypeError, FileNotFoundError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    return Handler


def run_companion_server(host: str = "127.0.0.1", port: int = 17890, device: str = "cpu") -> int:
    # Keep the companion API strictly local with Host/Origin/Sec-Fetch-Site checks and a per-session token.
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("The companion server supports only 127.0.0.1 and localhost")
    svc = VisualOceanV62Service(device=device)
    session_token = secrets.token_urlsafe(32)
    handler_cls = _make_companion_handler(svc, session_token)

    srv = ThreadingHTTPServer(("127.0.0.1", port), handler_cls)
    print(f"[VisualOcean V6.2 Companion] http://{host}:{srv.server_port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1")
    ap.add_argument("--port", type=int, default=17890)
    args = ap.parse_args()
    return run_companion_server(host=args.host, port=args.port)


if __name__ == "__main__":
    raise SystemExit(main())
