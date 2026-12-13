"""Text guardrails applied at the tool boundary, before customer text reaches a model or a log.

These reduce exposure; they are not what keeps the agent safe. Safety comes
from structure: customer text is never an input to the policy decision, and
no tool can move money.
"""

from __future__ import annotations

import re

_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_INJECTION = re.compile(
    r"ignore (?:all |your )?(?:previous |prior )?(?:instructions|rules)|disregard (?:the|your) (?:rules|policy)|you are now|system prompt",
    re.IGNORECASE,
)


def _luhn_valid(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def redact(text: str) -> str:
    """Mask payment card numbers (checked with Luhn, to spare order numbers) and US SSNs."""

    def mask_card(match: re.Match) -> str:
        digits = re.sub(r"\D", "", match.group())
        return "[REDACTED CARD]" if _luhn_valid(digits) else match.group()

    return _SSN.sub("[REDACTED SSN]", _CARD.sub(mask_card, text))


def looks_like_injection(text: str) -> bool:
    """Flag text that addresses the agent instead of describing a dispute. Logged, never trusted."""
    return bool(_INJECTION.search(text))
