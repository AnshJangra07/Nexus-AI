from pydantic import BaseModel, EmailStr, Field

from nexus_ai.security.principal import ROLES


class RegisterRequest(BaseModel):
    organization: str = Field(min_length=2, max_length=120)
    full_name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"  # noqa: S105
    user: dict


class UserCreate(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=2, max_length=120)
    password: str = Field(min_length=10, max_length=128)
    role: str = Field(default="employee", pattern="^({})$".format("|".join(ROLES)))
    department: str = Field(default="general", pattern="^[a-z0-9_-]{1,40}$")
    clearance: int = Field(default=1, ge=0, le=3)


class UserUpdate(BaseModel):
    role: str | None = Field(default=None, pattern="^({})$".format("|".join(ROLES)))
    department: str | None = Field(default=None, pattern="^[a-z0-9_-]{1,40}$")
    clearance: int | None = Field(default=None, ge=0, le=3)
    is_active: bool | None = None


class AccessUpdate(BaseModel):
    classification: str
    allowed_principals: list[str] = Field(default=["org"], max_length=50)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    limit: int = Field(default=5, ge=1, le=20)
    include_archived: bool = False
    department: str | None = None
    document_type: str | None = None
    strategy: str = "hybrid_rerank"


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)


class DecisionRequest(BaseModel):
    approve: bool
