"""Tool execution policy: allow-list, identity binding, human approval and audit.

Every tool call is mediated here. The model can only *propose* a call; arguments that
identify the caller are overwritten from the authenticated principal, write actions
need a second person's approval, and results are treated as untrusted text.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from pydantic import BaseModel, Field, ValidationError, model_validator
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from nexus_ai.core.errors import (
    Conflict,
    NotFound,
    PermissionDenied,
    ServiceUnavailable,
    Unprocessable,
)
from nexus_ai.db.models import ApprovalRequest, utcnow
from nexus_ai.security import audit
from nexus_ai.security.guardrails import neutralize, redact_secrets
from nexus_ai.security.principal import Principal
from nexus_ai.tools.backend import ToolBackend


class NoArgs(BaseModel):
    pass


class LeaveRequestArgs(BaseModel):
    start_date: date
    end_date: date
    reason: str = Field(default="", max_length=200)

    @model_validator(mode="after")
    def _range(self):
        if self.end_date < self.start_date:
            raise ValueError("end_date must not precede start_date")
        if (self.end_date - self.start_date).days > 30:
            raise ValueError("leave requests are limited to 31 days")
        return self


class DirectoryArgs(BaseModel):
    name: str = Field(min_length=2, max_length=60)


@dataclass(frozen=True)
class ToolPolicy:
    name: str
    description: str
    args: type[BaseModel]
    write: bool
    requires_approval: bool
    bind: Callable[[Principal], dict]  # arguments forced from the authenticated caller


ALLOWED_TOOLS: dict[str, ToolPolicy] = {p.name: p for p in [
    ToolPolicy("get_leave_balance", "Your remaining annual leave days", NoArgs, False, False,
               lambda p: {"employee_email": p.email}),
    ToolPolicy("lookup_employee", "Department and title for a colleague", DirectoryArgs, False,
               False, lambda p: {}),
    ToolPolicy("submit_leave_request", "Request leave for yourself (needs approval)",
               LeaveRequestArgs, True, True, lambda p: {"employee_email": p.email}),
]}


def _sanitize(value):
    if isinstance(value, str):
        return redact_secrets(neutralize(value))[0]
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize(v) for v in value]
    return value


class ToolService:
    def __init__(self, backend: ToolBackend | None):
        self.backend = backend
        self._discovered: set[str] | None = None

    def catalog(self, principal: Principal) -> list[dict]:
        """Tools that are both exposed by the server and explicitly allowed here."""
        if self.backend is None:
            return []
        if self._discovered is None:
            try:
                self._discovered = {t["name"] for t in self.backend.list_tools()}
            except ServiceUnavailable:
                return []  # tool server down: expose no tools rather than failing the page
        return [{"name": p.name, "description": p.description, "write": p.write,
                 "requires_approval": p.requires_approval}
                for p in ALLOWED_TOOLS.values() if p.name in self._discovered]

    def _execute(self, policy: ToolPolicy, principal_args: dict) -> dict:
        assert self.backend is not None
        return _sanitize(self.backend.call(policy.name, principal_args))

    def invoke(self, session: Session, principal: Principal, name: str, arguments: dict) -> dict:
        policy = ALLOWED_TOOLS.get(name)
        if policy is None or self.backend is None:
            audit.record(session, principal.org_id, principal.user_id, "tool.denied", name,
                         "denied", {"reason": "not allow-listed"})
            raise PermissionDenied(f"Tool '{name}' is not available")
        try:
            validated = policy.args(**arguments).model_dump(mode="json")
        except ValidationError as exc:
            raise Unprocessable(f"Invalid tool arguments: {exc.errors()[0]['msg']}") from exc
        final_args = {**validated, **policy.bind(principal)}  # caller identity always wins

        if policy.requires_approval:
            request = ApprovalRequest(org_id=principal.org_id, requester_id=principal.user_id,
                                      tool=name, arguments=final_args)
            session.add(request)
            session.flush()
            audit.record(session, principal.org_id, principal.user_id, "tool.approval_requested",
                         request.id, detail={"tool": name})
            return {"status": "pending_approval", "approval_id": request.id, "tool": name}

        try:
            result = self._execute(policy, final_args)
        except Exception:
            audit.record(session, principal.org_id, principal.user_id, "tool.invoke", name, "error")
            raise
        audit.record(session, principal.org_id, principal.user_id, "tool.invoke", name)
        return {"status": "ok", "tool": name, "result": result}

    def decide(self, session: Session, principal: Principal, approval_id: str, approve: bool) -> dict:
        principal.require("approvals:decide")
        request = session.get(ApprovalRequest, approval_id)
        if request is None or request.org_id != principal.org_id:
            raise NotFound("Approval request not found")
        if request.requester_id == principal.user_id:
            audit.record(session, principal.org_id, principal.user_id, "tool.self_approval_blocked",
                         approval_id, "denied")
            raise PermissionDenied("You cannot decide your own request")
        # Atomic compare-and-set: two concurrent approvers cannot both win.
        won = session.execute(
            update(ApprovalRequest)
            .where(ApprovalRequest.id == approval_id, ApprovalRequest.status == "pending")
            .values(status="approved" if approve else "rejected", decided_by=principal.user_id,
                    decided_at=utcnow())
        ).rowcount
        if not won:
            raise Conflict("This request has already been decided")
        session.refresh(request)
        outcome = {"id": request.id, "tool": request.tool, "status": request.status}
        if approve:
            try:
                request.result = self._execute(ALLOWED_TOOLS[request.tool], request.arguments)
                request.status = "executed"
            except Exception:
                request.status = "failed"
            outcome.update(status=request.status, result=request.result)
        audit.record(session, principal.org_id, principal.user_id, "tool.approval_decided",
                     approval_id, detail={"approved": approve, "final": request.status})
        return outcome

    def list_approvals(self, session: Session, principal: Principal) -> list[dict]:
        query = select(ApprovalRequest).where(ApprovalRequest.org_id == principal.org_id)
        if not principal.can("approvals:decide"):
            query = query.where(ApprovalRequest.requester_id == principal.user_id)
        rows = session.scalars(query.order_by(ApprovalRequest.created_at.desc()).limit(100))
        return [{"id": r.id, "tool": r.tool, "status": r.status, "requester_id": r.requester_id,
                 "arguments": r.arguments, "result": r.result} for r in rows]
