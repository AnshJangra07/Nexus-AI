"""Deterministic routing and text analysis used by the agent nodes."""

import re

from nexus_ai.core.text import coverage, negated, numbers, sentences, stem, terms

COMPARE = re.compile(
    r"\b(compar\w*|differen\w*|chang\w*|vs\.?|versus|previous\w*|prior|older|earlier|history|"
    r"before|since|updated|revised|evolv\w*|why was)\b", re.I)
YEAR = re.compile(r"\b(20\d{2})\b")
ISO_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
BALANCE = re.compile(r"\b(my|i)\b.*\b(leave|vacation|pto|holiday)s?\b|\b(leave|vacation|pto)\b.*\b(do i|have i|my)\b",
                     re.I)
BALANCE_ASK = re.compile(r"\b(balance|remaining|left|how many|how much|available)\b", re.I)
LEAVE_REQUEST = re.compile(r"\b(apply|request|submit|book|take|need)\b.*\bleave\b", re.I)
LOOKUP = re.compile(r"\b(who is|which department is|what department is|title of)\b\s+(?P<name>[A-Za-z][A-Za-z .'-]{2,40})", re.I)
CODE = re.compile(r"\b[A-Z]{2,6}(?:-[A-Z]{2,6})*-\d{2,5}\b")

THESAURUS = {
    "leave": ["vacation", "time off", "absence"], "vacation": ["leave", "time off"],
    "refund": ["reimbursement", "money back", "return"], "wfh": ["remote", "work from home"],
    "remote": ["work from home", "hybrid"], "salary": ["compensation", "pay"],
    "pay": ["salary", "compensation"], "fired": ["termination"], "quit": ["resignation"],
    "bonus": ["incentive", "variable pay"], "laptop": ["equipment", "device"],
    "outage": ["incident", "downtime"], "incident": ["outage", "severity"],
    "nda": ["non-disclosure", "confidentiality"], "expense": ["reimbursement", "claim"],
}


def plan_for(question: str) -> dict:
    """Supervisor + planner decision: intent, document scope and approved tools."""
    tools: list[dict] = []
    dates = ISO_DATE.findall(question)
    intent = "knowledge"
    if LEAVE_REQUEST.search(question) and len(dates) >= 2:
        tools.append({"name": "submit_leave_request",
                      "arguments": {"start_date": dates[0], "end_date": dates[1]}})
        intent = "personal"
    elif BALANCE.search(question) and BALANCE_ASK.search(question):
        tools.append({"name": "get_leave_balance", "arguments": {}})
        intent = "personal"
    elif (m := LOOKUP.search(question)):
        tools.append({"name": "lookup_employee", "arguments": {"name": m.group("name").strip(" ?.")}})
        intent = "personal"

    years = sorted(set(YEAR.findall(question)))
    comparison = bool(COMPARE.search(question)) or len(years) >= 2
    if comparison and intent == "knowledge":
        intent = "comparison"
    return {
        "intent": intent,
        "queries": [question],
        "include_archived": comparison,
        "per_version": comparison,
        "tools": tools,
        "years": years,
    }


def is_personal(question: str) -> bool:
    return bool(plan_for(question)["tools"])


def rewrite_query(question: str, attempt: int) -> list[str]:
    """Heuristic rewrite: expand with synonyms, then fall back to the bare keywords."""
    words = [stem(t) for t in re.findall(r"[a-z0-9]+", question.lower())]
    expansions: list[str] = []
    for word in words:
        expansions.extend(THESAURUS.get(word, []))
    keywords = " ".join(dict.fromkeys(terms(question)))
    variants = []
    if expansions:
        variants.append(f"{keywords} {' '.join(dict.fromkeys(expansions))}".strip())
    if attempt >= 1 or not variants:
        variants.append(keywords)
    return [v for v in dict.fromkeys(variants) if v and v != question]


def extract_codes(text: str) -> list[str]:
    return list(dict.fromkeys(CODE.findall(text)))


def find_conflicts(evidence: list[dict]) -> list[str]:
    """Sentences on the same topic, from different documents, that disagree on numbers."""
    flat = [(e["n"], e["document_id"], e["title"], s)
            for e in evidence if e["kind"] == "document" for s in sentences(e["text"])]
    found = []
    for i, (n1, d1, t1, s1) in enumerate(flat):
        for n2, d2, t2, s2 in flat[i + 1:]:
            if d1 == d2:
                continue
            a, b = set(terms(s1)), set(terms(s2))
            if len(a) < 3 or len(b) < 3 or len(a & b) / len(a | b) < 0.5:
                continue
            x, y = numbers(s1), numbers(s2)
            if (x and y and x != y) or negated(s1) != negated(s2):
                found.append(f"[{n1}] {t1} and [{n2}] {t2} disagree on the same point")
    return list(dict.fromkeys(found))[:3]


_CITE = re.compile(r"\[(\d{1,2})\]")
# "Policy Title v2 (active): ..." - a provenance label added by the extractive composer.
_LABEL = re.compile(r"^[^\n:]{3,120}\((?:active|archived|live|indexed)\):\s*")

QUESTION_SYNONYMS = {
    "reason": {"rationale", "because", "why", "due"}, "why": {"rationale", "because", "reason"},
    "cost": {"price", "fee", "charge"}, "long": {"period", "days", "weeks", "hours", "minutes"},
    "many": {"number", "total"}, "length": {"characters", "long", "chars"},
    "minimum": {"least", "min"}, "maximum": {"most", "max"}, "quickly": {"within", "minutes", "hours"},
    "changed": {"increased", "extended", "revised", "introduced", "reduced"},
    "change": {"increased", "extended", "revised", "introduced", "reduced"},
}


def expanded_coverage(query: str, passage: str) -> float:
    """Like `coverage`, but a query term may also be matched by a close synonym."""
    wanted = terms(query)
    if not wanted:
        return 0.0
    have = set(terms(passage))
    stemmed = {stem(w): w for w in QUESTION_SYNONYMS}
    hits = sum(1 for t in set(wanted)
               if t in have or any(stem(x) in have for x in QUESTION_SYNONYMS.get(stemmed.get(t, ""), ())))
    return hits / len(set(wanted))


def cited_numbers(text: str) -> set[int]:
    return {int(n) for n in _CITE.findall(text)}


def grounding(answer: str, evidence: dict[int, str]) -> tuple[float, list[str]]:
    """Share of answer sentences supported by the evidence they cite (all evidence if none cited)."""
    checked, unsupported = 0, []
    for sentence in sentences(answer):
        content = _LABEL.sub("", _CITE.sub("", sentence)).strip()
        if len(terms(content)) < 2:
            continue
        refs = cited_numbers(sentence) & set(evidence)
        pool = " ".join(evidence[n] for n in refs) if refs else " ".join(evidence.values())
        checked += 1
        supported = coverage(content, pool) >= 0.6 and numbers(content) <= numbers(pool) | numbers(
            " ".join(evidence.values()))
        if not supported:
            unsupported.append(content[:120])
    return (1.0 if not checked else 1 - len(unsupported) / checked), unsupported
