"""End-to-end HTTP handler and stateless HMAC session store integration tests."""

import io
import json
import unittest
from email.parser import Parser

from tutor.engine import submit_turn
from tutor.http_app import TutorHTTPHandler
from tutor.providers import ProviderUnavailable
from tutor.sessions import SessionStore


class _TestHandler(TutorHTTPHandler):
    store = SessionStore(secret=b"unit-test-secret-key")
    evaluator = staticmethod(
        lambda *_args, **_kwargs: {
            "kind": "partial",
            "misconception": "incomplete_trace",
            "score": 4,
            "message": "Hint 1: Start by calculating mid from low=0 and high=8.",
            "evidence": "Only an initial guess was provided.",
            "next_step": "Compute floor((low + high) / 2).",
        }
    )
    health_checker = staticmethod(
        lambda: {"ready": True, "provider": "mock", "model": "mock-model", "message": "AI ready"}
    )


class _InMemorySocket:
    """Minimal socket adapter allowing BaseHTTPRequestHandler to run without TCP ports."""

    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *_args, **_kwargs):
        return self._rfile if "r" in mode else self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def close(self) -> None:
        return None


def _dispatch(
    handler_cls: type[TutorHTTPHandler],
    method: str,
    path: str,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], str]:
    payload = json.dumps(body).encode("utf-8") if body is not None else b""
    req_headers = {"Host": "127.0.0.1:8000", **(headers or {})}
    if body is not None:
        req_headers.setdefault("Content-Type", "application/json")
        req_headers.setdefault("Content-Length", str(len(payload)))

    header_lines = "".join(f"{k}: {v}\r\n" for k, v in req_headers.items())
    raw = f"{method} {path} HTTP/1.1\r\n{header_lines}\r\n".encode("ascii") + payload
    sock = _InMemorySocket(raw)
    handler_cls(sock, ("127.0.0.1", 0), None)

    raw_response = sock._wfile.getvalue()
    head_bytes, _, body_bytes = raw_response.partition(b"\r\n\r\n")
    head_lines = head_bytes.decode("iso-8859-1").split("\r\n")
    status_code = int(head_lines[0].split(" ", 2)[1])
    parsed_headers = dict(Parser().parsestr("\r\n".join(head_lines[1:])).items())
    return status_code, parsed_headers, body_bytes.decode("utf-8")


class HTTPIntegrationTests(unittest.TestCase):
    def test_index_and_health_headers(self) -> None:
        status, headers, html = _dispatch(_TestHandler, "GET", "/")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(headers.get("Referrer-Policy"), "no-referrer")
        self.assertIn("Content-Security-Policy", headers)
        self.assertIn("Start Your Journey", html)
        self.assertIn('href="/study"', html)

        study_status, _, study_html = _dispatch(_TestHandler, "GET", "/study")
        self.assertEqual(study_status, 200)
        self.assertIn("Binary Search Essentials", study_html)
        self.assertIn('href="/practice"', study_html)

        practice_status, _, practice_html = _dispatch(_TestHandler, "GET", "/practice")
        self.assertEqual(practice_status, 200)
        self.assertIn("Locate the target element", practice_html)
        self.assertIn('src="/practice.js"', practice_html)

        css_status, css_headers, css = _dispatch(_TestHandler, "GET", "/styles.css")
        self.assertEqual(css_status, 200)
        self.assertIn("text/css", css_headers.get("Content-Type", ""))
        self.assertIn(".score-badge", css)

        js_status, js_headers, js = _dispatch(_TestHandler, "GET", "/practice.js")
        self.assertEqual(js_status, 200)
        self.assertIn("javascript", js_headers.get("Content-Type", ""))
        self.assertIn("/api/turn", js)

        h_status, _, h_body = _dispatch(_TestHandler, "GET", "/api/health")
        self.assertEqual(h_status, 200)
        self.assertTrue(json.loads(h_body)["ready"])

        missing_status, _, _ = _dispatch(_TestHandler, "GET", "/unknown")
        self.assertEqual(missing_status, 404)

    def test_vercel_rewritten_routes(self) -> None:
        idx_status, _, html = _dispatch(_TestHandler, "GET", "/api/index")
        self.assertEqual(idx_status, 200)
        self.assertIn("Start Your Journey", html)

        rw_idx_status, _, rw_html = _dispatch(_TestHandler, "GET", "/api/index?route=/")
        self.assertEqual(rw_idx_status, 200)
        self.assertIn("Start Your Journey", rw_html)

        rw_study_status, _, rw_study = _dispatch(_TestHandler, "GET", "/api/index?route=/study")
        self.assertEqual(rw_study_status, 200)
        self.assertIn("Binary Search Essentials", rw_study)

        rw_practice_status, _, rw_practice = _dispatch(
            _TestHandler, "GET", "/api/index?route=/practice"
        )
        self.assertEqual(rw_practice_status, 200)
        self.assertIn("Locate the target element", rw_practice)

        rw_health_status, _, rw_health = _dispatch(
            _TestHandler, "GET", "/api/index?route=/api/health"
        )
        self.assertEqual(rw_health_status, 200)
        self.assertTrue(json.loads(rw_health)["ready"])

        rw_run_status, _, rw_run = _dispatch(_TestHandler, "POST", "/api/index?route=/api/run", {})
        self.assertEqual(rw_run_status, 200)
        self.assertEqual(json.loads(rw_run)["problem"]["target"], 31)

    def test_run_turn_reset_and_security_validation(self) -> None:
        status, _, run_body = _dispatch(_TestHandler, "POST", "/api/run", {})
        self.assertEqual(status, 200)
        run = json.loads(run_body)
        run_id = run["id"]
        self.assertEqual(run["problem"]["target"], 31)

        # Cross-site requests must be refused.
        cs_status, _, _ = _dispatch(
            _TestHandler,
            "POST",
            "/api/turn",
            {"id": run_id, "message": "hi"},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(cs_status, 403)

        # Invalid show flag type rejected.
        bad_status, _, _ = _dispatch(
            _TestHandler, "POST", "/api/turn", {"id": run_id, "message": "hi", "show": "yes"}
        )
        self.assertEqual(bad_status, 400)

        # Valid turn increments counter and returns updated token.
        t_status, _, t_body = _dispatch(
            _TestHandler, "POST", "/api/turn", {"id": run_id, "message": "Guess 4"}
        )
        self.assertEqual(t_status, 200)
        turn_data = json.loads(t_body)
        self.assertEqual(turn_data["turns"], 1)
        self.assertEqual(turn_data["hints"], 1)
        self.assertEqual(turn_data["messages"][-1]["score"], 4)

        # Tampered token rejected.
        tampered_status, _, _ = _dispatch(
            _TestHandler, "POST", "/api/turn", {"id": run_id + "tamper", "message": "hi"}
        )
        self.assertEqual(tampered_status, 400)

        # Random mode generates a new array; same mode keeps it; default restores card array.
        rand_status, _, rand_body = _dispatch(
            _TestHandler, "POST", "/api/run", {"mode": "random", "previous": run_id}
        )
        self.assertEqual(rand_status, 200)
        rand_run = json.loads(rand_body)
        self.assertNotEqual(rand_run["problem"]["array"], run["problem"]["array"])

        same_status, _, same_body = _dispatch(
            _TestHandler, "POST", "/api/run", {"mode": "same", "previous": rand_run["id"]}
        )
        self.assertEqual(same_status, 200)
        self.assertEqual(json.loads(same_body)["problem"], rand_run["problem"])

        def_status, _, def_body = _dispatch(
            _TestHandler, "POST", "/api/run", {"mode": "default", "previous": rand_run["id"]}
        )
        self.assertEqual(def_status, 200)
        self.assertEqual(json.loads(def_body)["problem"]["target"], 31)

    def test_provider_failure_returns_503_and_preserves_session(self) -> None:
        status, _, run_body = _dispatch(_TestHandler, "POST", "/api/run", {})
        self.assertEqual(status, 200)
        run_id = json.loads(run_body)["id"]

        original_eval = _TestHandler.evaluator
        try:
            _TestHandler.evaluator = staticmethod(
                lambda *_, **__: (_ for _ in ()).throw(ProviderUnavailable("Down"))
            )
            err_status, _, err_body = _dispatch(
                _TestHandler, "POST", "/api/turn", {"id": run_id, "message": "my attempt"}
            )
            self.assertEqual(err_status, 503)
            self.assertIn("Down", json.loads(err_body)["error"])
        finally:
            _TestHandler.evaluator = original_eval

        # Original run_id still works with turns == 0 before this retry.
        ok_status, _, ok_body = _dispatch(
            _TestHandler, "POST", "/api/turn", {"id": run_id, "message": "my attempt"}
        )
        self.assertEqual(ok_status, 200)
        self.assertEqual(json.loads(ok_body)["turns"], 1)

    def test_stateless_hmac_token_recovery_across_store_instances(self) -> None:
        store_a = SessionStore(secret=b"shared-serverless-secret")
        store_b = SessionStore(secret=b"shared-serverless-secret")

        token, initial = store_a.create_run()
        self.assertEqual(initial["turns"], 0)

        # Simulate Turn 1 hitting a separate serverless instance (store_b).
        updated = store_b.run_turn(
            token,
            lambda st: submit_turn(st, "Show me the answer"),
        )
        self.assertTrue(updated["done"])
        self.assertEqual(updated["turns"], 1)

    def test_session_store_evicts_expired_runs_in_order(self) -> None:
        store = SessionStore(secret=b"ttl-test-secret", ttl_seconds=10)
        t1, _ = store.create_run()
        t2, _ = store.create_run()
        store._sessions[t1]["updated"] -= 20  # Mark first session expired
        t3, _ = store.create_run()
        self.assertNotIn(t1, store._sessions)
        self.assertIn(t2, store._sessions)
        self.assertIn(t3, store._sessions)


if __name__ == "__main__":
    unittest.main()
