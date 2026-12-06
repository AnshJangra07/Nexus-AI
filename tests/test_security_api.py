"""Authentication, tenant isolation, document ACLs and cache-leak regression tests."""

from sqlalchemy import select

from nexus_ai.db.models import AuditEvent, Chunk
from nexus_ai.security import audit
from tests.helpers import LEAVE, PASSWORD

SECRET = "The executive bonus pool for 2026 is 4 million dollars and the codename is Bluebird."


def test_register_login_me_and_bad_credentials(api):
    admin = api.register(email="boss@acme.example")
    me = api.get(admin, "/auth/me").json()
    assert me["role"] == "admin" and "users:manage" in me["permissions"]
    bad = api.client.post("/api/v1/auth/login", json={"email": "boss@acme.example", "password": "wrong-password"})
    unknown = api.client.post("/api/v1/auth/login", json={"email": "nobody@x.example", "password": "wrong-password"})
    assert bad.status_code == unknown.status_code == 401
    assert bad.json()["error"]["message"] == unknown.json()["error"]["message"]


def test_requests_without_valid_token_are_rejected(api):
    assert api.client.get("/api/v1/documents").status_code == 401
    assert api.client.get("/api/v1/documents", headers={"Authorization": "Bearer junk"}).status_code == 401


def test_forged_token_with_wrong_secret_is_rejected(api):
    from nexus_ai.security.tokens import issue_token
    admin = api.register()
    forged = issue_token(admin["user"]["id"], admin["user"]["org_id"], 0, "x" * 40, 5)
    assert api.client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {forged}"}).status_code == 401


def test_deactivation_and_role_change_revoke_tokens_immediately(api):
    admin = api.register()
    user = api.create_user(admin)
    assert api.get(user, "/auth/me").status_code == 200
    api.patch(admin, f"/users/{user['id']}", json={"department": "finance"})
    assert api.get(user, "/auth/me").status_code == 401  # token_version bumped
    fresh = {"token": api.login(user["email"])}
    api.patch(admin, f"/users/{user['id']}", json={"is_active": False})
    assert api.get(fresh, "/auth/me").status_code == 401
    assert api.client.post("/api/v1/auth/login", json={"email": user["email"], "password": PASSWORD}).status_code == 401


def test_employee_cannot_manage_users_or_read_audit(api):
    admin = api.register()
    employee = api.create_user(admin)
    assert api.get(employee, "/users").status_code == 403
    assert api.get(employee, "/admin/audit").status_code == 403
    assert api.post(employee, "/users", json={"email": "x@y.example", "full_name": "Xx Yy", "password": PASSWORD}).status_code == 403


def test_admin_cannot_lock_themselves_out(api):
    admin = api.register()
    assert api.patch(admin, f"/users/{admin['user']['id']}", json={"is_active": False}).status_code == 403


def test_tenant_isolation_for_documents_search_and_agent(api):
    acme, globex = api.register(org="Acme"), api.register(org="Globex")
    uploaded = api.upload(globex, "roadmap.md", SECRET, title="Globex Roadmap").json()
    assert api.upload(acme, "leave.md", LEAVE, title="Leave Policy").status_code == 202

    assert api.get(acme, f"/documents/{uploaded['document_id']}").status_code == 404
    assert api.get(acme, "/documents").json()[0]["title"] == "Leave Policy"
    own = api.search(acme, "bluebird bonus pool").json()["results"]
    assert all(r["title"] == "Leave Policy" and "Bluebird" not in r["text"] for r in own)
    assert "Bluebird" not in api.ask(acme, "What is the executive bonus pool codename?")["answer"]
    assert api.delete(acme, f"/documents/{uploaded['document_id']}").status_code == 404
    assert api.put(acme, f"/documents/{uploaded['document_id']}/access",
                   json={"classification": "public", "allowed_principals": ["org"]}).status_code == 404


def test_not_found_and_forbidden_are_indistinguishable(api):
    admin = api.register()
    employee = api.create_user(admin, department="engineering")
    doc = api.upload(admin, "s.md", SECRET, department="finance", classification="restricted",
                     allowed_principals="dept:finance").json()
    hidden = api.get(employee, f"/documents/{doc['document_id']}")
    missing = api.get(employee, "/documents/00000000-0000-0000-0000-000000000000")
    assert hidden.status_code == missing.status_code == 404
    assert hidden.json()["error"]["message"] == missing.json()["error"]["message"]


def test_document_acl_and_clearance_enforced_in_retrieval(api):
    admin = api.register()
    finance = api.create_user(admin, department="finance", clearance=2)
    engineer = api.create_user(admin, department="engineering", clearance=2)
    junior_finance = api.create_user(admin, department="finance", clearance=1)
    api.upload(admin, "comp.md", SECRET, title="Bonus Pool", department="finance",
               classification="confidential", allowed_principals="dept:finance")

    assert api.search(finance, "executive bonus pool").json()["results"]
    assert api.search(engineer, "executive bonus pool").json()["results"] == []  # wrong department
    assert api.search(junior_finance, "executive bonus pool").json()["results"] == []  # clearance 1 < 2
    assert api.search(admin, "executive bonus pool").json()["results"]


def test_per_user_acl_entry_grants_access(api):
    admin = api.register()
    alice = api.create_user(admin, department="engineering")
    bob = api.create_user(admin, department="engineering")
    api.upload(admin, "d.md", SECRET, title="Private", department="it",
               allowed_principals=f"user:{alice['id']}")
    assert api.search(alice, "bonus pool codename").json()["results"]
    assert api.search(bob, "bonus pool codename").json()["results"] == []


def test_answer_cache_does_not_leak_across_permission_scopes(api):
    """The central cache-safety property: a cached answer is never served to someone who
    could not have produced it."""
    admin = api.register()
    finance = api.create_user(admin, department="finance", clearance=2)
    engineer = api.create_user(admin, department="engineering", clearance=2)
    api.upload(admin, "comp.md", SECRET, title="Bonus Pool", department="finance",
               classification="confidential", allowed_principals="dept:finance")
    question = "What is the executive bonus pool codename?"

    first = api.ask(finance, question)
    assert first["status"] == "answered" and "Bluebird" in first["answer"]
    assert api.ask(finance, question)["cache_hit"] == "exact"

    leaked = api.ask(engineer, question)
    assert leaked["cache_hit"] is None and leaked["status"] == "abstained"
    assert "Bluebird" not in leaked["answer"]
    paraphrase = api.ask(engineer, "what is the codename of the executive bonus pool")
    assert "Bluebird" not in paraphrase["answer"] and paraphrase["cache_hit"] is None


def test_users_with_identical_access_share_cached_answers(api):
    admin = api.register()
    a, b = api.create_user(admin, department="engineering"), api.create_user(admin, department="sales")
    api.upload(admin, "leave.md", LEAVE, title="Leave Policy")
    first = api.ask(a, "How many days of annual leave do employees get?")
    second = api.ask(b, "How many days of annual leave do employees get?")
    assert first["cache_hit"] is None and second["cache_hit"] == "exact"
    assert "24 days" in second["answer"]


def test_semantic_cache_hit_for_paraphrase_but_not_for_changed_numbers(make_container):
    from fastapi.testclient import TestClient

    from nexus_ai.main import create_app
    from tests.helpers import Api
    container = make_container({"SEMANTIC_CACHE_THRESHOLD": 0.6})  # hash embedder is only lexical
    api = Api(TestClient(create_app(container=container)), container)
    admin = api.register()
    api.upload(admin, "leave.md", LEAVE, title="Leave Policy")
    api.ask(admin, "How many days of annual leave do employees get each year?")
    paraphrase = api.ask(admin, "How many days of annual leave do employees get per year?")
    assert paraphrase["cache_hit"] == "semantic"
    other = api.ask(admin, "How many days of annual leave do employees get in 2031?")
    assert other["cache_hit"] is None


def test_access_change_invalidates_cached_answers(api):
    admin = api.register()
    employee = api.create_user(admin, department="engineering")
    doc = api.upload(admin, "leave.md", LEAVE, title="Leave Policy").json()
    question = "How many days of annual leave do employees get?"
    assert "24 days" in api.ask(employee, question)["answer"]
    assert api.ask(employee, question)["cache_hit"] == "exact"
    api.put(admin, f"/documents/{doc['document_id']}/access",
            json={"classification": "restricted", "allowed_principals": ["dept:finance"]})
    after = api.ask(employee, question)
    assert after["status"] == "abstained" and after["cache_hit"] is None


def test_document_update_and_delete_invalidate_caches(api):
    admin = api.register()
    doc = api.upload(admin, "leave.md", LEAVE, title="Leave Policy").json()
    question = "How many days of annual leave do employees get?"
    assert "24 days" in api.ask(admin, question)["answer"]
    api.upload(admin, "leave.md", LEAVE.replace("24 days", "30 days"), document_id=doc["document_id"])
    updated = api.ask(admin, question)
    assert "30 days" in updated["answer"] and updated["cache_hit"] is None
    api.delete(admin, f"/documents/{doc['document_id']}")
    assert api.ask(admin, question)["status"] == "abstained"
    assert api.search(admin, "annual leave").json()["results"] == []


def test_manager_can_only_publish_within_own_department(api):
    admin = api.register()
    manager = api.create_user(admin, role="manager", department="hr", clearance=2)
    assert api.upload(manager, "a.md", LEAVE, department="hr").status_code == 202
    assert api.upload(manager, "b.md", LEAVE, department="finance").status_code == 403
    employee = api.create_user(admin)
    assert api.upload(employee, "c.md", LEAVE).status_code == 403


def test_manager_cannot_publish_above_clearance_or_lock_themselves_out(api):
    admin = api.register()
    manager = api.create_user(admin, role="manager", department="hr", clearance=1)
    assert api.upload(manager, "a.md", LEAVE, department="hr", classification="confidential").status_code == 403
    assert api.upload(manager, "a.md", LEAVE, department="hr", allowed_principals="dept:finance").status_code == 403


def test_invalid_acl_entries_rejected(api):
    admin = api.register()
    assert api.upload(admin, "a.md", LEAVE, allowed_principals="everyone").status_code == 422


def test_upload_validation(api):
    admin = api.register()
    assert api.client.post("/api/v1/documents", headers=api.headers(admin["token"]),
                           files={"file": ("run.exe", b"MZ", "application/octet-stream")}).status_code == 415
    assert api.client.post("/api/v1/documents", headers=api.headers(admin["token"]),
                           files={"file": ("empty.txt", b"", "text/plain")}).status_code == 422
    assert api.client.post("/api/v1/documents", headers=api.headers(admin["token"]),
                           files={"file": ("fake.pdf", b"not a pdf at all", "application/pdf")}).status_code == 415


def test_oversized_upload_rejected(make_container):
    from fastapi.testclient import TestClient

    from nexus_ai.main import create_app
    from tests.helpers import Api
    api = Api(TestClient(create_app(container=make_container({"MAX_UPLOAD_SIZE_MB": 1}))),
              None)
    api.container = api.client.app.state.container
    admin = api.register()
    big = api.client.post("/api/v1/documents", headers=api.headers(admin["token"]),
                          files={"file": ("big.txt", b"x" * (1024 * 1024 + 10), "text/plain")})
    assert big.status_code == 413


def test_path_traversal_filename_is_neutralized(api):
    admin = api.register()
    response = api.client.post("/api/v1/documents", headers=api.headers(admin["token"]),
                               files={"file": ("../../etc/passwd.txt", LEAVE.encode(), "text/plain")})
    assert response.status_code == 202
    assert api.get(admin, "/documents").json()[0]["versions"][0]["filename"] == "passwd.txt"


def test_audit_chain_is_tamper_evident(api, container):
    admin = api.register()
    api.upload(admin, "leave.md", LEAVE)
    api.ask(admin, "annual leave days?")
    assert api.get(admin, "/admin/audit/verify").json()["valid"] is True
    with container.db.session() as session:
        event = session.scalars(select(AuditEvent).where(AuditEvent.action == "document.upload")).first()
        event.detail = {"version": 99}
    assert api.get(admin, "/admin/audit/verify").json()["valid"] is False
    with container.db.session() as session:
        assert audit.verify_chain(session, admin["user"]["org_id"])["broken_at"] is not None


def test_retrieval_hydrates_from_database_not_stale_vector_payload(api, container):
    """If a vector payload were stale (e.g. ACL tightened but index lagging), no text is exposed."""
    admin = api.register()
    outsider = api.create_user(admin, department="engineering")
    doc = api.upload(admin, "s.md", SECRET, title="Bonus", department="finance",
                     allowed_principals="org").json()
    assert api.search(outsider, "bonus pool codename").json()["results"]
    # Tighten the ACL in the database only, simulating a failed index update.
    from nexus_ai.db.models import Document
    with container.db.session() as session:
        d = session.get(Document, doc["document_id"])
        d.allowed_principals = ["dept:finance"]
        from nexus_ai.ingestion.pipeline import bump_corpus_epoch
        bump_corpus_epoch(session, d.org_id)
    assert api.search(outsider, "bonus pool codename").json()["results"] == []
    with container.db.session() as session:
        assert session.scalars(select(Chunk)).first() is not None


def test_security_headers_and_request_id(api):
    response = api.client.get("/health/live", headers={"X-Request-ID": "abc12345-trace"})
    assert response.headers["X-Request-ID"] == "abc12345-trace"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert api.client.get("/health/live", headers={"X-Request-ID": "bad id\r\n"}).headers["X-Request-ID"] != "bad id"


def test_rate_limit_on_login(make_container):
    from fastapi.testclient import TestClient

    from nexus_ai.main import create_app
    container = make_container({"LOGIN_ATTEMPTS_PER_MINUTE": 3})
    client = TestClient(create_app(container=container))
    codes = [client.post("/api/v1/auth/login", json={"email": "a@b.example", "password": "xxxxxxxxxxx"}).status_code
             for _ in range(5)]
    assert codes[:3] == [401] * 3 and codes[3] == 429


def test_production_refuses_default_secret(make_settings):
    import pytest
    with pytest.raises(ValueError):
        make_settings(APP_ENV="production", JWT_SECRET="dev-only-insecure-secret-change-me-before-deploying")
