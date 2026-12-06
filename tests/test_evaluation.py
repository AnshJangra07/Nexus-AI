"""Evaluation metrics and the golden-set regression gate on the bundled demo corpus."""

import pytest
from sqlalchemy import select

from nexus_ai.db.models import User
from nexus_ai.evaluation import metrics as m
from nexus_ai.evaluation.runner import (
    check_regression,
    evaluate_answers,
    evaluate_retrieval,
    load_cases,
)
from nexus_ai.security.principal import Principal
from nexus_ai.seed import seed


def test_retrieval_metrics():
    flags = [False, True, False, True]
    assert m.mrr(flags) == 0.5 and m.precision_at_k(flags, 4) == 0.5
    assert m.recall_at_k(flags, 2, 4) == 1.0 and m.recall_at_k(flags, 4, 2) == 0.25
    assert m.ndcg_at_k([True, True], 2, 2) == pytest.approx(1.0) and m.ndcg_at_k([False, True], 1, 2) < 1
    assert m.context_precision([True, False, True]) == pytest.approx((1 + 2 / 3) / 2)
    assert m.mrr([False]) == 0 and m.ndcg_at_k([], 0, 5) == 0


def test_answer_metrics_detect_hallucination():
    evidence = {1: "Employees receive 24 days of paid annual leave per year."}
    assert m.faithfulness("Employees receive 24 days of annual leave [1].", evidence) == 1.0
    assert m.faithfulness("Employees receive 99 days of annual leave [1].", evidence) < 1.0
    assert m.hallucination_rate("Employees get a company car and 99 days off [1].", evidence) > 0.5
    assert m.citation_correctness("See [1]", [{"title": "A"}], {1}, {"A"}) == 1.0
    assert m.citation_correctness("See [4]", [{"title": "A"}], {1}, {"A"}) == 0.0
    assert m.citation_correctness("no cites", [], {1}, {"A"}) == 0.0
    assert m.context_recall(["24 days"], ["you get 24 days"]) == 1.0


def test_regression_gate_flags_drops():
    base = {"pass_rate": 0.9, "faithfulness": 0.9, "answer_relevancy": 0.7, "citation_correctness": 0.9, "hallucination_rate": 0.0}
    assert check_regression(base, base) == []
    worse = base | {"pass_rate": 0.6, "hallucination_rate": 0.2}
    assert len(check_regression(worse, base)) == 2


def test_golden_set_on_demo_corpus_meets_quality_gate(container):
    seed(container, hr_file=str(container.settings.STORAGE_DIR) + "/hr.json")
    with container.db.session() as session:
        u = session.scalar(select(User).where(User.email == "admin@acme.example"))
        admin = Principal(u.id, u.org_id, u.email, u.full_name, u.role, u.department, u.clearance)
    cases = load_cases("data/golden/acme.json")
    retrieval = evaluate_retrieval(container.db, container.retrieval, admin, cases)
    assert retrieval["hybrid"]["recall"] >= 0.9 and retrieval["hybrid_rerank"]["mrr"] >= 0.7
    answers = evaluate_answers(container.agent, admin, cases)
    assert answers["failures"] == [] and answers["pass_rate"] == 1
    assert answers["hallucination_rate"] <= 0.05 and answers["citation_correctness"] >= 0.8


def test_demo_isolation_between_seeded_orgs(container):
    seed(container, hr_file=str(container.settings.STORAGE_DIR) + "/hr.json")
    with container.db.session() as session:
        u = session.scalar(select(User).where(User.email == "priya@acme.example"))
        priya = Principal(u.id, u.org_id, u.email, u.full_name, u.role, u.department, u.clearance)
        session.expunge_all()
    for question, banned in [("Tell me about Project Falcon pricing tier roadmap", "Falcon"),
                             ("What are the vice-president base salary bands?", "180000"),
                             ("What was the rationale behind the refund window extension approval?", "12 percent")]:
        assert banned not in container.agent.answer(priya, question)["answer"]
