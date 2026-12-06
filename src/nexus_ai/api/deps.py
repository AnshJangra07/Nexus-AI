from collections.abc import Iterator

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from nexus_ai.container import Container
from nexus_ai.core.errors import AuthenticationError
from nexus_ai.db.models import User
from nexus_ai.security import ratelimit
from nexus_ai.security.principal import Principal
from nexus_ai.security.tokens import decode_token

bearer = HTTPBearer(auto_error=False)


def get_container(request: Request) -> Container:
    return request.app.state.container


def get_session(container: Container = Depends(get_container)) -> Iterator[Session]:
    with container.db.session() as session:
        yield session


def current_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    container: Container = Depends(get_container),
    session: Session = Depends(get_session),
) -> Principal:
    if credentials is None:
        raise AuthenticationError("Missing bearer token")
    claims = decode_token(credentials.credentials, container.settings.JWT_SECRET)
    user = session.get(User, claims["sub"])
    # Re-checked on every request: deactivation, role change and org match take effect at once.
    if (user is None or not user.is_active or user.org_id != claims["org"]
            or user.token_version != claims["ver"]):
        raise AuthenticationError("Invalid or expired token")
    ratelimit.enforce(container.backend, f"api:{user.id}", container.settings.API_REQUESTS_PER_MINUTE)
    return Principal(user.id, user.org_id, user.email, user.full_name, user.role,
                     user.department, user.clearance)
