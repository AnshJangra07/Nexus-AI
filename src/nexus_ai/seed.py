"""Demo tenant: two organizations, six users and a synthetic document corpus.

DEMO ONLY: it uses a published password and sample data. Never run it against a real deployment.
"""

import json
from pathlib import Path

from sqlalchemy import select

from nexus_ai.container import Container
from nexus_ai.db.models import Organization, User
from nexus_ai.security.passwords import hash_password
from nexus_ai.security.principal import Principal

DEMO_PASSWORD = "NexusDemo#2026"  # noqa: S105
SAMPLE_DIR = Path("data/sample_docs")

ACME_USERS = [
    ("admin@acme.example", "Asha Admin", "admin", "it", 3),
    ("hr.manager@acme.example", "Hari Rao", "manager", "hr", 2),
    ("fin.manager@acme.example", "Fatima Khan", "manager", "finance", 2),
    ("priya@acme.example", "Priya Sharma", "employee", "engineering", 1),
    ("rohan@acme.example", "Rohan Mehta", "employee", "finance", 1),
    ("auditor@acme.example", "Aditi Auditor", "auditor", "it", 2),
]

# (file, title, department, type, classification, allowed, document key for versions)
DOCS = [
    ("leave_policy_2025.md", "Employee Leave Policy", "hr", "policy", "internal", ["org"], "leave"),
    ("leave_policy_2026.md", "Employee Leave Policy", "hr", "policy", "internal", ["org"], "leave"),
    ("remote_work_policy.md", "Remote and Hybrid Work Policy", "hr", "policy", "internal", ["org"], None),
    ("refund_policy_v1.md", "Customer Refund Policy", "finance", "policy", "internal", ["org"], "refund"),
    ("refund_policy_v2.md", "Customer Refund Policy", "finance", "policy", "internal", ["org"], "refund"),
    ("refund_change_announcement.md", "Refund Policy Change Announcement", "finance", "memo",
     "internal", ["org"], None),
    ("management_approval_fin_ma_021.md", "Management Approval FIN-MA-021 - Refund Window Extension",
     "finance", "approval", "confidential", ["dept:finance", "role:manager"], None),
    ("executive_compensation_bands.md", "Executive Compensation Bands", "finance", "compensation",
     "restricted", ["dept:finance"], None),
    ("standard_nda_template.md", "Standard Mutual NDA Template", "hr", "template", "internal", ["org"], None),
    ("incident_response_runbook.md", "Incident Response Runbook", "hr", "runbook", "internal", ["org"], None),
    ("security_handbook.md", "Security Handbook", "hr", "handbook", "internal", ["org"], None),
    ("vendor_onboarding_notes.md", "Vendor Onboarding Notes", "hr", "notes", "internal", ["org"], None),
]
# Documents are published by an admin so seeding is not constrained by departments.


def _org(container: Container, name: str, slug: str, users: list[tuple]) -> dict[str, Principal]:
    principals = {}
    with container.db.session() as session:
        org = session.scalar(select(Organization).where(Organization.slug == slug))
        if org is None:
            org = Organization(name=name, slug=slug)
            session.add(org)
            session.flush()
        for email, full_name, role, department, clearance in users:
            user = session.scalar(select(User).where(User.email == email))
            if user is None:
                user = User(org_id=org.id, email=email, full_name=full_name, role=role,
                            department=department, clearance=clearance,
                            password_hash=hash_password(DEMO_PASSWORD))
                session.add(user)
                session.flush()
            principals[email] = Principal(user.id, org.id, email, full_name, role, department,
                                          clearance)
    return principals


def seed(container: Container, sample_dir: Path = SAMPLE_DIR,
         hr_file: str | Path | None = None) -> dict:
    acme = _org(container, "Acme Corp", "acme", ACME_USERS)
    globex = _org(container, "Globex Inc", "globex",
                  [("admin@globex.example", "Gita Globex", "admin", "it", 3)])
    hr = {email: {"name": p.full_name, "department": p.department,
                  "title": p.role.title(), "leave_balance": 24 - 3 * i}
          for i, (email, p) in enumerate(acme.items())}
    hr_file = hr_file or container.settings.HR_DATA_FILE
    Path(hr_file).parent.mkdir(parents=True, exist_ok=True)
    Path(hr_file).write_text(json.dumps(hr, indent=2), encoding="utf-8")

    def publish(admin: Principal, file: Path, **kwargs) -> dict:
        with container.db.session() as session, file.open("rb") as stream:
            return container.documents.upload(session, admin, stream, file.name, **kwargs)

    admin, ids = acme["admin@acme.example"], {}
    for filename, title, department, doc_type, classification, allowed, key in DOCS:
        result = publish(admin, sample_dir / filename, title=title, department=department,
                         document_type=doc_type, classification=classification,
                         allowed_principals=allowed, document_id=ids.get(key) if key else None)
        if key:
            ids.setdefault(key, result["document_id"])
        container.worker.drain()
    publish(globex["admin@globex.example"], sample_dir / "globex_roadmap.md",
            title="Globex Product Roadmap", department="it", classification="confidential")
    container.worker.drain()
    return {"acme_users": list(acme), "password": DEMO_PASSWORD}
