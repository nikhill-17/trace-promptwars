"""Thread-safe run session store with TTL cleanup and optional HMAC token fallback."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from typing import Any

from tutor.concept import generate_random_problem, get_default_problem
from tutor.engine import create_run_state, public_run_view

SESSION_TTL_SECONDS = 3600
MAX_SESSIONS = 1000


class SessionStore:
    """Manage active tutoring runs in memory with optional stateless HMAC persistence."""

    def __init__(self, secret: bytes | None = None, ttl_seconds: int = SESSION_TTL_SECONDS) -> None:
        env_secret = os.getenv("SESSION_SECRET", "").encode("utf-8")
        self._secret = secret or env_secret or secrets.token_bytes(32)
        self._ttl = ttl_seconds
        self._sessions: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _evict_expired_locked(self, now: float) -> None:
        expired = [k for k, v in self._sessions.items() if now - v["updated"] > self._ttl]
        for key in expired:
            del self._sessions[key]

    def _encode_state(self, state: dict[str, Any]) -> str:
        """Serialize learner-safe run state into an HMAC-authenticated opaque token."""
        snapshot = {
            "p": state["problem"],
            "t": state["turns"],
            "h": state["hints"],
            "c": state["clarified"],
            "d": state["done"],
            "m": state["messages"],
            "s": state["summary"],
            "u": int(state["updated"]),
        }
        raw = json.dumps(snapshot, separators=(",", ":"), sort_keys=True).encode("utf-8")
        payload_b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
        sig = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
        sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
        return f"v1.{payload_b64}.{sig_b64}"

    def _decode_state(self, token: str) -> dict[str, Any] | None:
        """Verify and reconstruct a run state from an HMAC-signed token."""
        parts = token.split(".")
        if len(parts) != 3 or parts[0] != "v1":
            return None
        _, payload_b64, sig_b64 = parts
        expected_sig = hmac.new(
            self._secret, payload_b64.encode("ascii"), hashlib.sha256
        ).digest()
        expected_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
        if not hmac.compare_digest(sig_b64, expected_b64):
            return None

        padding = "=" * (-len(payload_b64) % 4)
        try:
            raw = base64.urlsafe_b64decode(payload_b64 + padding)
            snap = json.loads(raw.decode("utf-8"))
        except (ValueError, json.JSONDecodeError):
            return None

        if time.time() - snap.get("u", 0) > self._ttl:
            return None

        messages = snap.get("m", [])
        history = [
            {
                "role": msg["role"],
                "content": msg["text"],
            }
            for msg in messages
            if isinstance(msg, dict) and msg.get("role") in ("user", "assistant")
        ]
        state = create_run_state(snap["p"])
        state.update(
            {
                "turns": int(snap["t"]),
                "hints": int(snap["h"]),
                "clarified": bool(snap["c"]),
                "done": bool(snap["d"]),
                "messages": messages,
                "history": history,
                "summary": snap.get("s"),
                "updated": float(snap["u"]),
            }
        )
        return state

    def _resolve_problem(self, mode: str, previous_token: str | None) -> dict[str, Any]:
        """Resolve problem for a new run from mode ('default' | 'same' | 'random')."""
        prev_problem: dict[str, Any] | None = None
        if previous_token:
            with self._lock:
                prev_state = self._sessions.get(previous_token)
            if prev_state is None:
                prev_state = self._decode_state(previous_token)
            if prev_state is not None:
                prev_problem = prev_state["problem"]

        if mode == "random":
            return generate_random_problem(prev_problem["array"] if prev_problem else None)
        if mode == "same" and prev_problem is not None:
            return {"array": list(prev_problem["array"]), "target": prev_problem["target"]}
        return get_default_problem()

    def create_run(
        self,
        *,
        mode: str = "default",
        previous: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Create and store a new tutoring run, returning (token, public_payload)."""
        if mode not in ("default", "same", "random"):
            raise ValueError("Invalid practice mode")
        problem = self._resolve_problem(mode, previous)
        state = create_run_state(problem)
        now = time.time()
        token = self._encode_state(state)
        with self._lock:
            self._evict_expired_locked(now)
            if len(self._sessions) >= MAX_SESSIONS:
                # Evict oldest entry when at capacity so legitimate new runs succeed.
                oldest = min(self._sessions, key=lambda k: self._sessions[k]["updated"])
                del self._sessions[oldest]
            self._sessions[token] = state
        return token, {"id": token, **public_run_view(state)}

    def run_turn(self, token: str, action: Any) -> dict[str, Any]:
        """Execute a locked turn callback and return updated public view + refreshed token."""
        with self._lock:
            state = self._sessions.get(token)
        if state is None:
            state = self._decode_state(token)
            if state is None:
                raise ValueError("Run expired. Start a new run.")
            with self._lock:
                self._sessions[token] = state

        with state["lock"]:
            result = action(state)
            new_token = self._encode_state(state)
            with self._lock:
                self._sessions.pop(token, None)
                self._sessions[new_token] = state

        return {"id": new_token, **result}
