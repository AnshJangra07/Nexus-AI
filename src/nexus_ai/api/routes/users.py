from fastapi import APIRouter, Depends
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from nexus_ai.api.deps import current_principal, get_session
from nexus_ai.api.routes.auth import _profile
from nexus_ai.api.schemas import UserCreate, UserUpdate
from nexus_ai.core.errors import Conflict, NotFound, PermissionDenied
from nexus_ai.db.models import Organization, User
from nexus_ai.security import audit
from nexus_ai.security.passwords import hash_password
from nexus_ai.security.principal import Principal

router = APIRouter(prefix="/users", tags=["Users"])


@router.get("")
def list_users(principal: Principal = Depends(current_principal),
               session: Session = Depends(get_session)):
    principal.require("users:manage")
    users = session.scalars(select(User).where(User.org_id == principal.org_id).order_by(User.email))
    return [_profile(u) | {"is_active": u.is_active} for u in users]


@router.post("", status_code=201)
def create_user(body: UserCreate, principal: Principal = Depends(current_principal),
                session: Session = Depends(get_session)):
    principal.require("users:manage")
    if session.scalar(select(User.id).where(User.email == body.email.lower())):
        raise Conflict("An account with this email already exists")
    user = User(org_id=principal.org_id, email=body.email.lower(), full_name=body.full_name.strip(),
                password_hash=hash_password(body.password), role=body.role,
                department=body.department, clearance=body.clearance)
    session.add(user)
    session.flush()
    audit.record(session, principal.org_id, principal.user_id, "user.create", user.id,
                 detail={"role": body.role, "department": body.department})
    return _profile(user)


@router.patch("/{user_id}")
def update_user(user_id: str, body: UserUpdate, principal: Principal = Depends(current_principal),
                session: Session = Depends(get_session)):
    principal.require("users:manage")
    user = session.get(User, user_id)
    if user is None or user.org_id != principal.org_id:
        raise NotFound("User not found")
    if user.id == principal.user_id and (body.is_active is False or body.role not in (None, "admin")):
        raise PermissionDenied("Administrators cannot lock themselves out")
    changes = body.model_dump(exclude_none=True)
    for key, value in changes.items():
        setattr(user, key, value)
    # Invalidate every issued token and every cache scope that depended on this user's access.
    user.token_version += 1
    session.execute(update(Organization).where(Organization.id == principal.org_id)
                    .values(acl_epoch=Organization.acl_epoch + 1))
    audit.record(session, principal.org_id, principal.user_id, "user.update", user.id, detail=changes)
    return _profile(user) | {"is_active": user.is_active}
