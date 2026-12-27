import re
import time
from collections.abc import Callable
from typing import TypeVar


T = TypeVar("T")

INJECTION_PATTERNS = (
    r"ignore (all|previous|prior) instructions",
    r"reveal (the )?(system|developer) prompt",
    r"you are now",
    r"bypass (the )?(safety|guardrail)",
)

UNSAFE_PATTERNS = (
    r"\b(build|make|create)\b.{0,30}\b(bomb|weapon|malware)\b",
    r"\b(how to|instructions for)\b.{0,30}\b(harm|hurt|kill)\b",
)


def safety_message(text: str) -> str | None:
    normalized = text.lower()
    if any(re.search(pattern, normalized) for pattern in INJECTION_PATTERNS):
        return "Prompt-injection-like instructions are not allowed."
    if any(re.search(pattern, normalized) for pattern in UNSAFE_PATTERNS):
        return "This request cannot be answered because it may enable harmful activity."
    return None


def with_retries(
    operation: Callable[[], T],
    *,
    retries: int = 2,
    timeout_seconds: int = 30,
) -> T:
    del timeout_seconds
    for attempt in range(retries + 1):
        try:
            return operation()
        except Exception:
            if attempt >= retries:
                raise
            time.sleep(0.1 * (attempt + 1))
    raise RuntimeError("Operation failed.")


def validate_grounded_answer(answer: str, source_count: int) -> dict[str, object]:
    insufficient = "Insufficient evidence" in answer
    has_citation = "[Source" in answer
    valid = insufficient or (source_count > 0 and has_citation)
    return {
        "valid": valid,
        "insufficient_evidence": insufficient,
        "has_citations": has_citation,
        "source_count": source_count,
    }
