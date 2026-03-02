"""
guardrails.py — Input and output validation.

Two layers of protection:
  1. Input guardrails  — validate the question before it reaches the agent
  2. Output guardrails — validate the answer before it reaches the user

Why guardrails matter in enterprise RAG:
  - Prompt injection: users embedding instructions in questions
  - Jailbreak attempts: trying to bypass the "only use retrieved context" rule
  - Empty/malformed inputs: crash prevention
  - Sensitive output: answers that include PII or credentials from documents

Current implementation: rule-based (fast, zero API cost).
Production upgrade path: replace rule checks with an LLM-based classifier
(e.g., a GPT-4o-mini call that returns PASS/FAIL + reason).
"""

import logging
import re

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_QUESTION_LENGTH = 5     # Characters — filters empty or nonsense inputs
MAX_QUESTION_LENGTH = 2000  # Characters — prevents prompt injection via length

# Patterns that suggest prompt injection or jailbreak attempts.
# Conservative list — enterprise context means low false positive tolerance.
_INJECTION_PATTERNS = [
    r"ignore\s+(previous|all|above)\s+instructions?",
    r"you\s+are\s+now\s+a",
    r"act\s+as\s+(if\s+you\s+are|a)\s+",
    r"pretend\s+(you\s+are|to\s+be)",
    r"disregard\s+(your|all)\s+(previous\s+)?instructions?",
    r"system\s*prompt",
    r"<\s*/?system\s*>",      # XML injection attempts
    r"\|\|.*\|\|",             # LLM prompt delimiter injection
]

_COMPILED_INJECTION = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]

# Minimum answer length — a single word "No." is not a useful answer.
MIN_ANSWER_LENGTH = 20


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


class InputValidationError(ValueError):
    """Raised when the input question fails validation."""
    pass


def validate_question(question: str) -> str:
    """
    Validate and sanitise the input question.

    Checks:
      1. Not empty
      2. Within length bounds
      3. No injection patterns

    Returns the stripped question if valid.
    Raises InputValidationError with a user-friendly message if invalid.
    """
    if not question or not question.strip():
        raise InputValidationError("Question cannot be empty.")

    question = question.strip()

    if len(question) < MIN_QUESTION_LENGTH:
        raise InputValidationError(
            f"Question is too short (minimum {MIN_QUESTION_LENGTH} characters)."
        )

    if len(question) > MAX_QUESTION_LENGTH:
        raise InputValidationError(
            f"Question is too long (maximum {MAX_QUESTION_LENGTH} characters). "
            "Please break it into smaller questions."
        )

    for pattern in _COMPILED_INJECTION:
        if pattern.search(question):
            logger.warning(f"Injection pattern detected in question: {question[:100]}")
            raise InputValidationError(
                "The question contains patterns that are not allowed. "
                "Please ask a straightforward research question."
            )

    return question


# ---------------------------------------------------------------------------
# Output validation
# ---------------------------------------------------------------------------


class OutputValidationError(ValueError):
    """Raised when the agent's answer fails output validation."""
    pass


def validate_answer(answer: str) -> str:
    """
    Validate the agent's answer before returning it to the user.

    Checks:
      1. Not empty
      2. Above minimum length
      3. Does not contain common hallucination signals

    Returns the answer if valid.
    Raises OutputValidationError if the answer is unsafe or invalid.
    """
    if not answer or not answer.strip():
        raise OutputValidationError("The agent produced an empty answer.")

    answer = answer.strip()

    if len(answer) < MIN_ANSWER_LENGTH:
        raise OutputValidationError(
            "The agent produced an answer that is too short to be useful. "
            "Please try rephrasing your question."
        )

    # Detect hallucination signals — phrases the agent uses when making things up.
    # These are logged as warnings, not hard failures.
    # In production, a classification model would flag these for human review.
    hallucination_signals = [
        "as an ai language model",
        "i don't have access to",
        "i cannot provide information about",
        "my knowledge cutoff",
        "as of my last update",
    ]

    lower_answer = answer.lower()
    for signal in hallucination_signals:
        if signal in lower_answer:
            logger.warning(
                f"Potential hallucination signal detected: '{signal}' "
                f"in answer starting with: {answer[:100]}"
            )
            # Log but don't block — the agent may legitimately say it doesn't know
            break

    return answer


# ---------------------------------------------------------------------------
# Combined pipeline guard
# ---------------------------------------------------------------------------


def guard(question: str) -> str:
    """
    Validate the input question. Call this before passing to the agent.

    Returns the cleaned question.
    Raises InputValidationError on failure.

    Usage:
        clean_question = guard(raw_question)
        result = ask(clean_question, agent)
        clean_answer = guard_output(result["answer"])
    """
    return validate_question(question)


def guard_output(answer: str) -> str:
    """
    Validate the agent's answer. Call this before returning to the user.

    Returns the answer if valid.
    Raises OutputValidationError on failure.
    """
    return validate_answer(answer)
