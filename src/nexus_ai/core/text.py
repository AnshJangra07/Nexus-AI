"""Small, dependency-free text utilities shared by retrieval, agents and evaluation."""

import re

STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could", "did", "do", "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or", "our", "ours", "should", "so", "some", "such", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "to", "was", "we", "were", "what", "when", "where", "which", "who", "whom", "why", "will", "with", "would", "you", "your", "about", "please", "tell", "show", "give", "explain", "compare", "get", "gets", "many", "much", "any", "all", "new", "between", "versus", "vs", "company", "companys", "policy", "policies", "employee", "employees"]
)

_TOKEN = re.compile(r"[a-z0-9]+(?:[-.'][a-z0-9]+)*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*%?")
NEGATIONS = frozenset({"not", "no", "never", "without", "cannot", "except", "excluding"})


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace("\N{RIGHT SINGLE QUOTATION MARK}", "'"))


def stem(token: str) -> str:
    """A deliberately light stemmer: enough to match plurals and verb endings."""
    if token.endswith("'s"):
        token = token[:-2]
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix) and not token.endswith("ss"):
            token = token[: -len(suffix)]
            break
    if len(token) > 3 and token.endswith("e"):
        token = token[:-1]
    return token


def terms(text: str) -> list[str]:
    """Stemmed content terms (stopwords removed)."""
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS]


def coverage(query: str, passage: str) -> float:
    """Fraction of distinct query content terms present in the passage."""
    wanted = set(terms(query))
    if not wanted:
        return 0.0
    return len(wanted & set(terms(passage))) / len(wanted)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s and s.strip()]


def numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def negated(text: str) -> bool:
    tokens = tokenize(text)
    return any(t in NEGATIONS or t.endswith("n't") for t in tokens)
