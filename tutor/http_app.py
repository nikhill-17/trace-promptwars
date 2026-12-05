"""Shared HTTP request handler, cached static assets, and security headers."""

from __future__ import annotations

import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from tutor.engine import submit_turn
from tutor.providers import ProviderUnavailable, check_health, evaluate_turn
from tutor.sessions import SessionStore

MAX_REQUEST_BYTES = 32768
MAX_MESSAGE_CHARS = 8000
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

_STATIC_ROUTES: dict[str, tuple[str, str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8", "no-store"),
    "/study": ("study.html", "text/html; charset=utf-8", "no-store"),
    "/practice": ("practice.html", "text/html; charset=utf-8", "no-store"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8", "public, max-age=300"),
    "/practice.js": ("practice.js", "application/javascript; charset=utf-8", "public, max-age=300"),
}

_HTML_CSP = (
    "default-src 'self'; "
    "img-src 'self' data:; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)


@lru_cache(maxsize=8)
def _load_static_asset(filename: str) -> bytes:
    """Read and cache immutable static assets in memory to eliminate repeat disk I/O."""
    return (STATIC_DIR / filename).read_bytes()


class TutorHTTPHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the Concept Card UI and JSON tutoring endpoints."""

    store: SessionStore = SessionStore()
    evaluator = staticmethod(evaluate_turn)
    health_checker = staticmethod(check_health)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Suppress default stderr request logs to avoid leaking learner inputs."""
        return

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        cache_control: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        if content_type.startswith("text/html"):
            self.send_header("Content-Security-Policy", _HTML_CSP)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _read_json_body(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc

        if not 0 < length <= MAX_REQUEST_BYTES:
            raise ValueError("Invalid request size")

        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Request body must be valid JSON") from exc

        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        return data

    def _route_path(self) -> str:
        """Resolve logical route path for both direct HTTP and Vercel rewrites."""
        parsed = urlparse(self.path)
        route_values = parse_qs(parsed.query).get("route")
        if route_values:
            return route_values[0]
        if parsed.path == "/api/index":
            return "/"
        return parsed.path

    def do_GET(self) -> None:
        """Serve the multi-page frontend assets and non-sensitive AI health endpoint."""
        path = self._route_path()
        if path == "/api/health":
            self._send_json(200, self.health_checker())
            return
        asset = _STATIC_ROUTES.get(path)
        if asset is not None:
            filename, content_type, cache_control = asset
            self._send_bytes(200, _load_static_asset(filename), content_type, cache_control)
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        """Handle /api/run and /api/turn mutations with strict input validation."""
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            self._send_json(403, {"error": "Cross-site request refused"})
            return

        path = self._route_path()
        try:
            data = self._read_json_body()
            if path == "/api/run":
                mode = data.get("mode", "same")
                previous = data.get("previous")
                if not isinstance(mode, str) or mode not in ("default", "same", "random"):
                    raise ValueError("Invalid practice mode")
                if previous is not None and not isinstance(previous, str):
                    raise ValueError("Invalid run ID")
                _, payload = self.store.create_run(mode=mode, previous=previous)
                self._send_json(200, payload)
                return

            if path != "/api/turn":
                self._send_json(404, {"error": "Not found"})
                return

            token = data.get("id")
            message = data.get("message", "")
            show_solution = data.get("show", False)

            if not isinstance(token, str) or not token:
                raise ValueError("Run expired. Start a new run.")
            if (
                not isinstance(message, str)
                or len(message) > MAX_MESSAGE_CHARS
                or type(show_solution) is not bool
            ):
                raise ValueError("Invalid learner input")

            payload = self.store.run_turn(
                token,
                lambda state: submit_turn(
                    state,
                    message,
                    show_solution=show_solution,
                    evaluator=self.evaluator,
                ),
            )
            self._send_json(200, payload)
        except ProviderUnavailable as exc:
            self._send_json(503, {"error": str(exc)})
        except (ValueError, KeyError, TypeError) as exc:
            self._send_json(400, {"error": str(exc)})
