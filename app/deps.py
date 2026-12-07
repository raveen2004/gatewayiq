import math
import secrets
from datetime import datetime

from fastapi import Depends, Header, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .db import ApiKey, Tenant, UsageLog, utcnow
from .security import hash_key

bearer = HTTPBearer(auto_error=False)


def get_db(request: Request):
    db = request.app.state.SessionLocal()
    try:
        yield db
    finally:
        db.close()


def require_admin(request: Request, x_admin_token: str | None = Header(default=None)):
    expected = request.app.state.settings.admin_token.encode()
    if not x_admin_token or not secrets.compare_digest(x_admin_token.encode(), expected):
        raise HTTPException(401, "invalid admin token")


def month_start() -> datetime:
    return utcnow().replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def tokens_used_this_month(db: Session, tenant_id: int) -> int:
    total = db.scalar(
        select(func.coalesce(func.sum(UsageLog.prompt_tokens + UsageLog.completion_tokens), 0)).where(
            UsageLog.tenant_id == tenant_id, UsageLog.created_at >= month_start()
        )
    )
    return int(total or 0)


def _authenticate(request: Request, creds: HTTPAuthorizationCredentials | None, db: Session) -> Tenant:
    if creds is None:
        raise HTTPException(401, "missing API key", headers={"WWW-Authenticate": "Bearer"})
    key = db.scalar(
        select(ApiKey).where(ApiKey.key_hash == hash_key(creds.credentials), ApiKey.active.is_(True))
    )
    if key is None:
        raise HTTPException(401, "invalid API key", headers={"WWW-Authenticate": "Bearer"})
    tenant = db.get(Tenant, key.tenant_id)
    allowed, retry_after = request.app.state.limiter.check(tenant.id, tenant.rpm_limit)
    if not allowed:
        raise HTTPException(
            429,
            detail={"code": "rate_limited", "message": "too many requests"},
            headers={"Retry-After": str(math.ceil(retry_after))},
        )
    return tenant


def get_tenant_any(
    request: Request,
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: Session = Depends(get_db),
) -> Tenant:
    """Auth + rate limit only (used for read-only endpoints like /v1/usage)."""
    return _authenticate(request, creds, db)


def get_tenant(
    request: Request,
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
    db: Session = Depends(get_db),
) -> Tenant:
    """Auth + rate limit + monthly token quota (used for anything that costs money)."""
    tenant = _authenticate(request, creds, db)
    if tokens_used_this_month(db, tenant.id) >= tenant.monthly_token_quota:
        raise HTTPException(429, detail={"code": "quota_exceeded", "message": "monthly token quota exhausted"})
    return tenant
