"""Core package for the Trace AI Binary Search Learning Companion."""

from tutor.concept import (
    CONCEPT_CARD_TEXT,
    PRACTICE_ARRAY,
    PRACTICE_TARGET,
    format_worked_solution,
    generate_random_problem,
    get_default_problem,
    trace_binary_search,
)
from tutor.engine import (
    LABEL_DEMONSTRATED,
    LABEL_DEVELOPING,
    LABEL_GETTING_STARTED,
    MAX_CLARIFICATIONS,
    MAX_HINTS,
    MAX_TURNS,
    create_run_state,
    is_plain_solution_request,
    is_prompt_injection,
    public_run_view,
    submit_turn,
)
from tutor.providers import ProviderUnavailable, check_health, evaluate_turn
from tutor.sessions import SessionStore

__all__ = [
    "CONCEPT_CARD_TEXT",
    "LABEL_DEMONSTRATED",
    "LABEL_DEVELOPING",
    "LABEL_GETTING_STARTED",
    "MAX_CLARIFICATIONS",
    "MAX_HINTS",
    "MAX_TURNS",
    "PRACTICE_ARRAY",
    "PRACTICE_TARGET",
    "ProviderUnavailable",
    "SessionStore",
    "check_health",
    "create_run_state",
    "evaluate_turn",
    "format_worked_solution",
    "generate_random_problem",
    "get_default_problem",
    "is_plain_solution_request",
    "is_prompt_injection",
    "public_run_view",
    "submit_turn",
    "trace_binary_search",
]
