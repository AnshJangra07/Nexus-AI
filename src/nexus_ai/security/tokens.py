from datetime import UTC, datetime, timedelta

import jwt

from nexus_ai.core.errors import AuthenticationError

ALGORITHM = "HS256"
ISSUER = "nexus-ai"


def issue_token(user_id: str, org_id: str, token_version: int, secret: str, minutes: int) -> str:
    now = datetime.now(UTC)
    claims = {
        "sub": user_id,
        "org": org_id,
        "ver": token_version,
        "iss": ISSUER,
        "iat": now,
        "exp": now + timedelta(minutes=minutes),
    }
    return jwt.encode(claims, secret, algorithm=ALGORITHM)


def decode_token(token: str, secret: str) -> dict:
    try:
        return jwt.decode(
            token,
            secret,
            algorithms=[ALGORITHM],
            issuer=ISSUER,
            options={"require": ["exp", "sub", "org", "ver"]},
        )
    except jwt.PyJWTError as exc:
        raise AuthenticationError("Invalid or expired token") from exc
