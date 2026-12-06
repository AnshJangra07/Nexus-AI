"""The authenticated caller and the authorization rules that apply to it.

This module is the single definition of "who may see what". Retrieval, document
APIs, tools and caches all derive their decisions from it.
"""

import hashlib
from dataclasses import dataclass

from nexus_ai.core.errors import PermissionDenied

ROLES = ("admin", "manager", "employee", "auditor")
CLASSIFICATIONS = ("public", "internal", "confidential", "restricted")

PERMISSIONS: dict[str, frozenset[str]] = {
    "admin": frozenset(
        {"users:manage", "documents:write", "audit:read", "jobs:manage", "approvals:decide",
         "usage:read"}
    ),
    "manager": frozenset({"documents:write", "approvals:decide"}),
    "auditor": frozenset({"audit:read", "usage:read"}),
    "employee": frozenset(),
}


def classification_level(name: str) -> int:
    return CLASSIFICATIONS.index(name)


@dataclass(frozen=True)
class Principal:
    user_id: str
    org_id: str
    email: str
    full_name: str
    role: str
    department: str
    clearance: int

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def grants(self) -> frozenset[str]:
        """Strings that a document ACL may list to admit this caller."""
        return frozenset(
            {"org", f"dept:{self.department}", f"role:{self.role}", f"user:{self.user_id}"}
        )

    def can(self, permission: str) -> bool:
        return permission in PERMISSIONS.get(self.role, frozenset())

    def require(self, permission: str) -> None:
        if not self.can(permission):
            raise PermissionDenied(f"Missing permission: {permission}")

    def can_read(self, org_id: str, classification: int, allowed: list[str]) -> bool:
        if org_id != self.org_id or classification > self.clearance:
            return False
        return self.is_admin or bool(self.grants() & set(allowed))

    def can_manage(self, org_id: str, department: str, classification: int,
                   allowed: list[str]) -> bool:
        """Write access: admins anywhere in the tenant, managers within their department."""
        if not self.can("documents:write") or not self.can_read(org_id, classification, allowed):
            return False
        return self.is_admin or department == self.department

    @property
    def scope_hash(self) -> str:
        """Identifies an authorization scope; used to partition every cache."""
        raw = "|".join([self.org_id, str(self.clearance), str(self.is_admin),
                        *sorted(self.grants())])
        return hashlib.sha256(raw.encode()).hexdigest()[:32]
