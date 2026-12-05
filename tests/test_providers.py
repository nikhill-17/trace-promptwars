"""Tests for Gemini and Ollama provider configuration, health reporting, and error safety."""

import io
import json
import os
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from tutor.concept import get_default_problem, trace_binary_search
from tutor.providers import (
    DEFAULT_GEMINI_MODEL,
    ProviderConfig,
    ProviderUnavailable,
    check_health,
    evaluate_turn,
)


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None


class ProviderTests(unittest.TestCase):
    def test_provider_selection_prefers_gemini_when_key_present(self) -> None:
        cfg = ProviderConfig(
            provider="auto",
            gemini_api_key="test-secret-key",
            gemini_model=DEFAULT_GEMINI_MODEL,
            ollama_url="http://127.0.0.1:11434",
            ollama_model="qwen2.5:3b",
            timeout_seconds=20.0,
        )
        self.assertEqual(cfg.active_provider(), "gemini")
        health = check_health(cfg)
        self.assertTrue(health["ready"])
        self.assertEqual(health["provider"], "gemini")
        self.assertNotIn("test-secret-key", json.dumps(health))

    def test_deprecated_gemini_model_env_migrates_to_default(self) -> None:
        with patch.dict(os.environ, {"GEMINI_MODEL": "gemini-2.5-flash", "GEMINI_API_KEY": "k"}):
            cfg = ProviderConfig.from_env()
        self.assertEqual(cfg.gemini_model, DEFAULT_GEMINI_MODEL)

    def test_gemini_call_uses_header_key_and_parses_structured_json(self) -> None:
        cfg = ProviderConfig(
            provider="gemini",
            gemini_api_key="secret-gemini-key",
            gemini_model=DEFAULT_GEMINI_MODEL,
            ollama_url="http://127.0.0.1:11434",
            ollama_model="qwen2.5:3b",
            timeout_seconds=15.0,
        )
        problem = get_default_problem()
        reference = trace_binary_search(problem["array"], problem["target"])
        captured_requests = []

        def fake_urlopen(req, timeout=0):  # noqa: ARG001
            captured_requests.append(req)
            return _FakeResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "kind": "partial",
                                                "misconception": "boundary_update_error",
                                                "score": 6,
                                                "message": "Good first mid! How does low update next?",
                                                "evidence": "Identified mid=4 and array[4]=23.",
                                                "next_step": "Practice updating low = mid + 1.",
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                }
            )

        with patch("tutor.providers.urlopen", side_effect=fake_urlopen):
            result = evaluate_turn(
                [{"role": "user", "content": "mid is 4, value 23"}],
                problem,
                reference,
                next_turn=1,
                hints_used=0,
                clarified=False,
                config=cfg,
            )

        self.assertEqual(result["kind"], "partial")
        self.assertEqual(result["score"], 6)
        self.assertEqual(len(captured_requests), 1)
        req = captured_requests[0]
        self.assertNotIn("secret-gemini-key", req.full_url)
        self.assertEqual(req.get_header("X-goog-api-key"), "secret-gemini-key")

    def test_gemini_http_error_raises_provider_unavailable_without_secret_leak(self) -> None:
        cfg = ProviderConfig(
            provider="gemini",
            gemini_api_key="secret-gemini-key",
            gemini_model=DEFAULT_GEMINI_MODEL,
            ollama_url="http://127.0.0.1:11434",
            ollama_model="qwen2.5:3b",
            timeout_seconds=15.0,
        )
        problem = get_default_problem()
        reference = trace_binary_search(problem["array"], problem["target"])
        err = HTTPError(
            "https://generativelanguage.googleapis.com",
            403,
            "Forbidden",
            {},
            io.BytesIO(b"bad key secret-gemini-key"),
        )

        with patch("tutor.providers.urlopen", side_effect=err):
            with self.assertRaises(ProviderUnavailable) as ctx:
                evaluate_turn(
                    [{"role": "user", "content": "test"}],
                    problem,
                    reference,
                    next_turn=1,
                    hints_used=0,
                    clarified=False,
                    config=cfg,
                )
        self.assertNotIn("secret-gemini-key", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
