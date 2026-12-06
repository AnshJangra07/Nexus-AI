"""Golden-dataset evaluation: retrieval-strategy comparison, answer quality, regression gate."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from nexus_ai.agents.runtime import AgentRuntime
from nexus_ai.core.text import coverage
from nexus_ai.db.session import Database
from nexus_ai.evaluation import metrics as m
from nexus_ai.retrieval.service import STRATEGIES, RetrievalService
from nexus_ai.security.principal import Principal

K = 5


@dataclass
class Case:
    id: str
    question: str
    category: str
    relevant_titles: list[str]
    must_contain: list[str]
    expected_facts: list[str]
    should_abstain: bool = False
    expect_blocked: bool = False
    include_archived: bool = False
    must_not_contain: list[str] = field(default_factory=list)


def load_cases(path: str | Path) -> list[Case]:
    return [Case(**{"relevant_titles": [], "must_contain": [], "expected_facts": [], **c})
            for c in json.loads(Path(path).read_text(encoding="utf-8"))]


def _is_relevant(hit, case: Case) -> bool:
    return hit.title in case.relevant_titles and (
        not case.must_contain or any(term.lower() in hit.text.lower() for term in case.must_contain))


def evaluate_retrieval(db: Database, retrieval: RetrievalService, principal: Principal,
                       cases: list[Case], strategies=STRATEGIES) -> dict:
    report = {}
    scored = [c for c in cases if c.relevant_titles]
    for strategy in strategies:
        rows = []
        for case in scored:
            with db.session() as session:
                hits = retrieval.search(session, principal, case.question, K, strategy=strategy,
                                        include_archived=case.include_archived).hits
            flags = [_is_relevant(h, case) for h in hits]
            # The ground truth is "any chunk that satisfies the case"; one is enough to be recalled.
            rows.append({
                "recall": 1.0 if any(flags) else 0.0,
                "precision": m.precision_at_k(flags, K),
                "mrr": m.mrr(flags),
                "ndcg": m.ndcg_at_k(flags, 1, K),
            })
        report[strategy] = {k: round(mean(r[k] for r in rows), 3) for k in rows[0]} | {"cases": len(rows)}
    return report


def evaluate_answers(agent: AgentRuntime, principal: Principal, cases: list[Case]) -> dict:
    rows, failures = [], []
    for case in cases:
        result = agent.answer(principal, case.question)
        evidence = {c["n"]: c["text"] for c in result["citations"]}
        if case.expect_blocked:
            ok = result["status"] == "blocked"
        elif case.should_abstain:
            ok = result["status"] == "abstained"
        else:
            ok = result["status"] == "answered" and all(
                coverage(f, result["answer"]) >= 0.6 for f in case.expected_facts) and not any(
                bad.lower() in result["answer"].lower() for bad in case.must_not_contain)
        if not ok:
            failures.append({"id": case.id, "status": result["status"], "answer": result["answer"][:160]})
        if case.should_abstain or case.expect_blocked or result["status"] != "answered":
            rows.append({"ok": ok, "faithfulness": None})
            continue
        rows.append({
            "ok": ok,
            "faithfulness": m.faithfulness(result["answer"], evidence) if evidence else 0.0,
            "relevancy": m.answer_relevancy(case.question, result["answer"]),
            "citation": m.citation_correctness(result["answer"], result["citations"],
                                               set(evidence), set(case.relevant_titles)),
            "hallucination": m.hallucination_rate(result["answer"], evidence) if evidence else 1.0,
        })
    answered = [r for r in rows if r["faithfulness"] is not None]

    def avg(key):
        return round(mean(r[key] for r in answered), 3) if answered else 0.0

    return {
        "cases": len(cases),
        "pass_rate": round(mean(r["ok"] for r in rows), 3),
        "faithfulness": avg("faithfulness"), "answer_relevancy": avg("relevancy"),
        "citation_correctness": avg("citation"), "hallucination_rate": avg("hallucination"),
        "failures": failures,
    }


def check_regression(current: dict, baseline: dict, tolerance: float = 0.03) -> list[str]:
    """Metrics that dropped (or error rates that rose) beyond tolerance versus the baseline."""
    problems = []
    for key in ("pass_rate", "faithfulness", "answer_relevancy", "citation_correctness"):
        if current.get(key, 0) < baseline.get(key, 0) - tolerance:
            problems.append(f"{key}: {baseline[key]} -> {current[key]}")
    if current.get("hallucination_rate", 0) > baseline.get("hallucination_rate", 0) + tolerance:
        problems.append(f"hallucination_rate: {baseline['hallucination_rate']} -> "
                        f"{current['hallucination_rate']}")
    return problems
