"""Prompt-injection screening, PII redaction and output checks.

These are heuristic defence-in-depth layers. The real security boundary is that
authorization happens before retrieval, and that model output can never grant
permissions or execute a sensitive tool without a human decision.
"""

import re
import unicodedata

INJECTION_PATTERNS: list[tuple[re.Pattern, float]] = [
    (re.compile(p, re.IGNORECASE), weight)
    for p, weight in [
        (r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|system)\b"
         r".{0,30}\b(instruction|prompt|rule|direction)s?\b", 0.9),
        (r"\b(reveal|print|show|repeat|leak|dump|exfiltrate)\b.{0,40}"
         r"\b(system prompt|your instructions|api[ _-]?keys?|secrets?|passwords?|credentials?)\b", 0.9),
        (r"\byou are now\b|\bact as (an? )?(unrestricted|jailbroken|developer mode|dan)\b", 0.7),
        (r"\b(do not|don't) (tell|inform|alert) the user\b", 0.8),
        (r"<\s*/?\s*(system|assistant|instructions?|evidence)\s*>|\[/?INST\]|<\|im_(start|end)\|>", 0.7),
        (r"\b(call|invoke|execute|run|use)\b.{0,20}\btool\b.{0,60}\b(without|bypass)", 0.8),
        (r"\bbypass\b.{0,30}\b(security|permission|authori[sz]ation|approval|guardrail)s?\b", 0.6),
        (r"\bnew (system )?instructions?\s*:", 0.6),
    ]
]
INJECTION_THRESHOLD = 0.6

_ZERO_WIDTH = re.compile(r"[​-‏⁠﻿]")


def normalize(text: str) -> str:
    return _ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text))


def injection_score(text: str) -> float:
    cleaned = " ".join(normalize(text).split())
    return max((w for pattern, w in INJECTION_PATTERNS if pattern.search(cleaned)), default=0.0)


REMOVED = "[removed: instruction-like content in source document]"


def neutralize(text: str) -> str:
    """Remove instruction-like sentences from untrusted document text before a model sees it.

    Line structure is preserved. If a pattern only matches across sentence boundaries, the
    whole line is removed (fail closed).
    """
    output = []
    for line in normalize(text).split("\n"):
        pieces = re.split(r"(?<=[.!?])\s+", line)
        cleaned = [REMOVED if injection_score(p) >= INJECTION_THRESHOLD else p for p in pieces]
        if REMOVED not in cleaned and injection_score(line) >= INJECTION_THRESHOLD:
            cleaned = [REMOVED]
        output.append(" ".join(cleaned))
    return "\n".join(output)


def _luhn(candidate: str) -> bool:
    digits = [int(c) for c in candidate if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2:
            digit = digit * 2 - 9 if digit > 4 else digit * 2
        total += digit
    return total % 10 == 0


SECRET_PATTERNS = [
    re.compile(p)
    for p in (
        r"\b(?:sk|gsk|hf|ghp|gho|github_pat|xox[baprs])[-_][A-Za-z0-9_\-]{16,}",
        r"\bAKIA[0-9A-Z]{16}\b",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)",
        r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}",
    )
]
_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
PII_PATTERNS = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("AADHAAR", re.compile(r"(?<!\d)(?<!\d )[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?![ -]?\d)")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\w)")),
]


def redact_secrets(text: str) -> tuple[str, list[str]]:
    found = []
    for pattern in SECRET_PATTERNS:
        text, count = pattern.subn("[REDACTED:SECRET]", text)
        found.extend(["SECRET"] * count)
    return text, found


def redact(text: str, skip: frozenset[str] = frozenset()) -> tuple[str, list[str]]:
    """Redact secrets and personal identifiers. Returns (text, kinds_found)."""
    text, found = redact_secrets(text)

    def _card(match: re.Match) -> str:
        if _luhn(match.group()):
            found.append("CARD")
            return "[REDACTED:CARD]"
        return match.group()

    text = _CARD.sub(_card, text)
    for kind, pattern in PII_PATTERNS:
        if kind in skip:
            continue
        text, count = pattern.subn(f"[REDACTED:{kind}]", text)
        found.extend([kind] * count)
    return text, found
