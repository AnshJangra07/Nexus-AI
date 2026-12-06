import re

from fastapi import APIRouter, Depends, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from nexus_ai.api.deps import current_principal, get_container, get_session
from nexus_ai.api.schemas import LoginRequest, RegisterRequest, TokenResponse
from nexus_ai.container import Container
from nexus_ai.core.errors import AuthenticationError, Conflict, PermissionDenied
from nexus_ai.db.models import Organization, User, new_id
from nexus_ai.security import audit, ratelimit
from nexus_ai.security.passwords import hash_password, verify_password
from nexus_ai.security.principal import Principal
from nexus_ai.security.tokens import issue_token

router = APIRouter(prefix="/auth", tags=["Auth"])


def _profile(user: User) -> dict:
    return {"id": user.id, "email": user.email, "full_name": user.full_name, "role": user.role,
            "department": user.department, "clearance": user.clearance, "org_id": user.org_id}


def _token(container: Container, user: User) -> TokenResponse:
    token = issue_token(user.id, user.org_id, user.token_version, container.settings.JWT_SECRET,
                        container.settings.ACCESS_TOKEN_MINUTES)
    return TokenResponse(access_token=token, user=_profile(user))


@router.post("/register", response_model=TokenResponse, status_code=201)
def register(body: RegisterRequest, request: Request, container: Container = Depends(get_container),
             session: Session = Depends(get_session)):
    """Create a new organization (tenant) and its first administrator."""
    if not container.settings.ALLOW_ORG_REGISTRATION:
        raise PermissionDenied("Organization registration is disabled")
    ratelimit.enforce(container.backend, f"register:{request.client.host if request.client else '-'}",
                      5, 3600)
    email = body.email.lower()
    if session.scalar(select(User.id).where(User.email == email)):
        raise Conflict("An account with this email already exists")
    slug = re.sub(r"[^a-z0-9]+", "-", body.organization.lower()).strip("-")[:60] or "org"
    if session.scalar(select(Organization.id).where(Organization.slug == slug)):
        slug = f"{slug}-{new_id()[:6]}"
    org = Organization(name=body.organization.strip(), slug=slug)
    session.add(org)
    session.flush()
    user = User(org_id=org.id, email=email, full_name=body.full_name.strip(),
                password_hash=hash_password(body.password), role="admin", department="it",
                clearance=3)
    session.add(user)
    session.flush()
    audit.record(session, org.id, user.id, "org.register", org.id)
    return _token(container, user)


@router.post("/login", response_model=TokenResponse)
def login(body: LoginRequest, request: Request, container: Container = Depends(get_container),
          session: Session = Depends(get_session)):
    email = body.email.lower()
    limit = container.settings.LOGIN_ATTEMPTS_PER_MINUTE
    ratelimit.enforce(container.backend, f"login-ip:{request.client.host if request.client else '-'}",
                      limit * 3)
    ratelimit.enforce(container.backend, f"login:{email}", limit)
    user = session.scalar(select(User).where(User.email == email))
    ok = verify_password(body.password, user.password_hash if user else None)
    if not ok or not user or not user.is_active:
        if user:
            audit.record(session, user.org_id, user.id, "auth.login", "", "denied")
        raise AuthenticationError("Incorrect email or password")
    audit.record(session, user.org_id, user.id, "auth.login")
    return _token(container, user)


@router.get("/me")
def me(principal: Principal = Depends(current_principal)):
    return {"id": principal.user_id, "email": principal.email, "full_name": principal.full_name,
            "role": principal.role, "department": principal.department,
            "clearance": principal.clearance, "org_id": principal.org_id,
            "permissions": sorted(p for p in ("users:manage", "documents:write", "audit:read",
                                              "jobs:manage", "approvals:decide", "usage:read")
                                  if principal.can(p))}
