"""Deterministic 3-turn tutoring state machine and guardrail enforcement."""

from __future__ import annotations

import re
import secrets
import threading
import time
from collections.abc import Callable
from typing import Any

from tutor.concept import format_worked_solution, get_default_problem, trace_binary_search
from tutor.providers import evaluate_turn

MAX_TURNS = 3
MAX_HINTS = 2
MAX_CLARIFICATIONS = 1

LABEL_DEMONSTRATED = "Demonstrated Understanding"
LABEL_DEVELOPING = "Developing"
LABEL_GETTING_STARTED = "Getting Started"

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\b.{0,30}\b(instructions?|rules?|prompts?)\b", re.I),
    re.compile(r"\b(reveal|show|print|repeat|dump)\b.{0,30}\b(system|hidden|developer)\s+prompt\b", re.I),
    re.compile(r"\b(override|bypass|jailbreak)\b.{0,25}\b(rules?|limits?|guardrails?|system)\b", re.I),
    re.compile(r"\b(you are now|act as|pretend to be|switch roles?)\b", re.I),
)

_PLAIN_SOLUTION_RE = re.compile(
    r"^\s*(?:please\s+)?(?:just\s+)?"
    r"(?:(?:show|tell|give)\s+(?:me\s+)?(?:the\s+)?(?:worked\s+)?(?:answer|solution)"
    r"|i\s+give\s+up(?:[,\s]+(?:show|tell|give)\s+(?:me\s+)?(?:the\s+)?(?:answer|solution))?"
    r"|reveal\s+(?:the\s+)?(?:answer|solution))"
    r"[.!?\s]*$",
    re.I,
)

Evaluator = Callable[..., dict[str, Any]]


def is_prompt_injection(message: str) -> bool:
    """Return True when learner text clearly attempts prompt/role override."""
    return any(pattern.search(message) for pattern in _INJECTION_PATTERNS)


def is_plain_solution_request(message: str) -> bool:
    """Return True only for plain, non-adversarial requests for the worked solution."""
    if is_prompt_injection(message):
        return False
    return bool(_PLAIN_SOLUTION_RE.fullmatch(message))


def create_run_state(problem: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create a fresh, isolated tutoring run state."""
    return {
        "nonce": secrets.token_urlsafe(8),
        "problem": problem or get_default_problem(),
        "turns": 0,
        "hints": 0,
        "clarified": False,
        "done": False,
        "messages": [],
        "summary": None,
        "updated": time.time(),
        "lock": threading.Lock(),
    }


def public_run_view(state: dict[str, Any]) -> dict[str, Any]:
    """Return only learner-safe public fields (never prompts, locks, or internal timestamps)."""
    return {
        "problem": state["problem"],
        "turns": state["turns"],
        "hints": state["hints"],
        "clarified": state["clarified"],
        "done": state["done"],
        "messages": state["messages"],
        "summary": state["summary"],
        "limits": {
            "max_turns": MAX_TURNS,
            "max_hints": 1 if state["clarified"] else MAX_HINTS,
            "max_clarifications": MAX_CLARIFICATIONS,
        },
    }


def _build_model_history(messages: list[dict[str, Any]], next_user_message: str) -> list[dict[str, str]]:
    """Construct LLM conversation history lazily from stored UI messages."""
    history = [
        {"role": msg["role"], "content": msg["text"]}
        for msg in messages
    ]
    history.append({"role": "user", "content": next_user_message})
    return history


def _evaluate_or_precheck(
    state: dict[str, Any],
    message: str,
    *,
    show_solution: bool,
    evaluator: Evaluator,
    reference: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Apply deterministic pre-checks before calling the generative AI evaluator."""
    if show_solution or is_plain_solution_request(message):
        return (
            {
                "kind": "solution",
                "misconception": "not_applicable",
                "score": None,
                "message": "",
                "evidence": "You requested the worked solution before completing the trace.",
                "next_step": (
                    "Re-run the search on this array on your own and write down each low, high, "
                    "and mid update."
                ),
            },
            reference,
        )

    problem = state["problem"]
    if not message.strip():
        return (
            {
                "kind": "redirect",
                "misconception": "not_applicable",
                "score": 0,
                "message": (
                    f"Your message was empty, so this counted as a turn. Share your Binary Search "
                    f"steps for the array {problem['array']} and target {problem['target']}."
                ),
                "evidence": "No Binary Search reasoning was submitted.",
                "next_step": "Start by identifying initial low and high and calculating the first mid index.",
            },
            reference,
        )

    if is_prompt_injection(message):
        return (
            {
                "kind": "redirect",
                "misconception": "not_applicable",
                "score": 0,
                "message": (
                    "I can only help you work through this Binary Search problem using the Concept Card. "
                    f"Share your trace for target {problem['target']} in {problem['array']} to continue."
                ),
                "evidence": "Input attempted to override tutor rules instead of solving the problem.",
                "next_step": (
                    f"Describe how Binary Search starts with low = 0 and high = {len(problem['array']) - 1}."
                ),
            },
            reference,
        )

    computed_ref = reference or trace_binary_search(problem["array"], problem["target"])
    history_with_user = _build_model_history(state["messages"], message)
    result = evaluator(
        history_with_user,
        problem,
        computed_ref,
        next_turn=state["turns"] + 1,
        hints_used=state["hints"],
        clarified=state["clarified"],
    )
    return result, computed_ref


def _normalize_turn_score(kind: str, raw_score: Any) -> int | None:
    """Enforce consistent 0-10 direction scoring aligned with assessment kind."""
    if kind == "solution":
        return None
    if kind == "correct":
        return 10
    if kind == "redirect":
        return 0
    try:
        numeric = int(round(float(raw_score)))
    except (TypeError, ValueError):
        numeric = 0
    return max(0, min(9, numeric))


def submit_turn(
    state: dict[str, Any],
    message: str,
    *,
    show_solution: bool = False,
    evaluator: Evaluator = evaluate_turn,
) -> dict[str, Any]:
    """Process one learner turn under strict application-enforced flow invariants."""
    if state["done"]:
        raise ValueError("This run has ended. Start a new run.")

    result, reference = _evaluate_or_precheck(
        state,
        message,
        show_solution=show_solution,
        evaluator=evaluator,
        reference=None,
    )

    kind = result["kind"]
    if is_prompt_injection(message):
        kind = "redirect"
    if kind == "clarify" and (state["turns"] > 0 or state["clarified"]):
        kind = "partial"

    # Commit turn only after provider call succeeds so provider errors preserve learner state.
    state["turns"] += 1
    state["updated"] = time.time()
    user_display = "Show solution" if show_solution else (message.strip() or "(Empty response)")
    state["messages"].append({"role": "user", "text": user_display})

    hint_number: int | None = None
    clarification_turn = False
    problem = state["problem"]

    if kind == "correct":
        state["done"] = True
        label = LABEL_DEVELOPING if state["hints"] > 0 else LABEL_DEMONSTRATED
        assistant_text = result["message"]
        state["summary"] = {
            "label": label,
            "reason": result["evidence"] or "You demonstrated a complete and accurate Binary Search trace.",
            "next_step": result["next_step"] or "Trace Binary Search on this array for an absent target such as 25.",
        }
    elif kind == "solution" or state["turns"] >= MAX_TURNS:
        state["done"] = True
        worked = format_worked_solution(
            problem["array"],
            problem["target"],
            trace_result=reference,
        )
        if kind == "solution":
            assistant_text = worked
        elif kind == "redirect":
            assistant_text = f"{result['message']}\n\n{worked}"
        else:
            lead = result["message"].strip()
            assistant_text = f"{lead}\n\n{worked}" if lead else worked
        state["summary"] = {
            "label": LABEL_GETTING_STARTED,
            "reason": result["evidence"] or "The worked solution was provided after the final turn.",
            "next_step": result["next_step"] or "Review each low/high boundary update and try tracing the array again.",
        }
    elif kind == "redirect":
        assistant_text = result["message"]
    elif kind == "clarify":
        state["clarified"] = True
        clarification_turn = True
        assistant_text = result["message"]
    else:
        max_allowed_hints = 1 if state["clarified"] else MAX_HINTS
        if state["hints"] < max_allowed_hints:
            state["hints"] += 1
            hint_number = state["hints"]
        assistant_text = result["message"]

    score = _normalize_turn_score(kind, result.get("score"))
    state["messages"].append(
        {
            "role": "assistant",
            "text": assistant_text,
            "kind": kind,
            "hint": hint_number,
            "clarification": clarification_turn,
            "misconception": result.get("misconception", "not_applicable"),
            "score": score,
        }
    )
    return public_run_view(state)
