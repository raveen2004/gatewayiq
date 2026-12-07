import json
import time
import uuid
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .config import Settings
from .db import ApiKey, Base, Document, Tenant, UsageLog, make_engine, make_session_factory
from .deps import get_db, get_tenant, get_tenant_any, month_start, require_admin, tokens_used_this_month
from .providers import AnthropicProvider, MockProvider, OpenAIProvider, Provider, estimate_tokens
from .rag.embeddings import HashEmbedder, OpenAIEmbedder
from .rag.store import add_document, search
from .ratelimit import RateLimiter
from .router import AllProvidersFailed, ProviderRouter
from .security import KEY_PREFIX, generate_api_key, hash_key


# ----------------------------------------------------------------- schemas
class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    model: str | None = None
    max_tokens: int = Field(default=512, ge=1, le=4096)
    stream: bool = False


class TenantCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    rpm_limit: int | None = Field(default=None, ge=1)
    monthly_token_quota: int | None = Field(default=None, ge=1)


class DocumentCreate(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    text: str = Field(min_length=1)


class RagQuery(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=10)
    model: str | None = None


# ----------------------------------------------------------------- factories
def build_providers(settings: Settings) -> list[Provider]:
    providers: list[Provider] = []
    for name in settings.provider_names:
        if name == "mock":
            providers.append(MockProvider())
        elif name == "openai":
            if not settings.openai_api_key:
                raise ValueError("provider 'openai' requires OPENAI_API_KEY")
            providers.append(OpenAIProvider(settings.openai_api_key, settings.openai_base_url))
        elif name == "anthropic":
            if not settings.anthropic_api_key:
                raise ValueError("provider 'anthropic' requires ANTHROPIC_API_KEY")
            providers.append(AnthropicProvider(settings.anthropic_api_key))
        else:
            raise ValueError(f"unknown provider '{name}'")
    return providers


def build_embedder(settings: Settings):
    if settings.embedder == "openai":
        if not settings.openai_api_key:
            raise ValueError("embedder 'openai' requires OPENAI_API_KEY")
        return OpenAIEmbedder(settings.openai_api_key, settings.openai_base_url)
    return HashEmbedder(settings.embedding_dim)


def create_app(settings: Settings | None = None, providers: list[Provider] | None = None) -> FastAPI:
    settings = settings or Settings()
    engine = make_engine(settings.database_url)
    Base.metadata.create_all(engine)

    app = FastAPI(title="LLM Gateway + RAG Platform", version="0.1.0")
    app.state.settings = settings
    app.state.SessionLocal = make_session_factory(engine)
    app.state.limiter = RateLimiter()
    app.state.router = ProviderRouter(
        providers if providers is not None else build_providers(settings),
        failure_threshold=settings.breaker_failure_threshold,
        cooldown_s=settings.breaker_cooldown_seconds,
    )
    app.state.embedder = build_embedder(settings)

    # ------------------------------------------------------------- helpers
    def log_usage(tenant_id, kind, provider, model, pt, ct, cost, latency_ms, status) -> None:
        # Own session: streaming responses outlive the request's DB dependency.
        with app.state.SessionLocal() as db:
            db.add(
                UsageLog(
                    tenant_id=tenant_id, kind=kind, provider=provider, model=model,
                    prompt_tokens=pt, completion_tokens=ct, cost_usd=cost,
                    latency_ms=latency_ms, status=status,
                )
            )
            db.commit()

    def provider_by_name(name: str) -> Provider | None:
        return next((p for p in app.state.router.providers if p.name == name), None)

    async def run_completion(tenant_id: int, messages: list[dict], model, max_tokens, kind: str):
        start = time.perf_counter()
        try:
            result = await app.state.router.complete(messages, model, max_tokens)
        except AllProvidersFailed as e:
            log_usage(tenant_id, kind, "none", model or "-", 0, 0, 0.0, (time.perf_counter() - start) * 1000, "error")
            raise HTTPException(502, detail={"code": "all_providers_failed", "errors": e.errors})
        provider = provider_by_name(result.provider)
        cost = provider.cost(result.prompt_tokens, result.completion_tokens) if provider else 0.0
        log_usage(
            tenant_id, kind, result.provider, result.model, result.prompt_tokens,
            result.completion_tokens, cost, (time.perf_counter() - start) * 1000, "ok",
        )
        return result

    def completion_body(result) -> dict:
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "model": result.model,
            "provider": result.provider,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": result.text}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.prompt_tokens + result.completion_tokens,
            },
        }

    # ------------------------------------------------------------- routes
    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "providers": [
                {"name": p.name, "circuit_open": app.state.router.is_open(p.name)}
                for p in app.state.router.providers
            ],
        }

    # --- admin
    @app.post("/admin/tenants", status_code=201, dependencies=[Depends(require_admin)])
    def create_tenant(body: TenantCreate, db: Session = Depends(get_db)):
        tenant = Tenant(
            name=body.name,
            rpm_limit=body.rpm_limit or settings.default_rpm,
            monthly_token_quota=body.monthly_token_quota or settings.default_monthly_token_quota,
        )
        db.add(tenant)
        try:
            db.flush()
        except IntegrityError:
            db.rollback()
            raise HTTPException(409, "tenant name already exists")
        api_key = generate_api_key()
        db.add(ApiKey(tenant_id=tenant.id, key_hash=hash_key(api_key), prefix=api_key[: len(KEY_PREFIX) + 4]))
        db.commit()
        return {
            "id": tenant.id,
            "name": tenant.name,
            "rpm_limit": tenant.rpm_limit,
            "monthly_token_quota": tenant.monthly_token_quota,
            "api_key": api_key,  # shown once; only the hash is stored
        }

    @app.get("/admin/usage", dependencies=[Depends(require_admin)])
    def admin_usage(db: Session = Depends(get_db)):
        rows = db.execute(
            select(
                Tenant.id,
                Tenant.name,
                func.count(UsageLog.id),
                func.coalesce(func.sum(UsageLog.prompt_tokens + UsageLog.completion_tokens), 0),
                func.coalesce(func.sum(UsageLog.cost_usd), 0.0),
            )
            .outerjoin(UsageLog, UsageLog.tenant_id == Tenant.id)
            .group_by(Tenant.id, Tenant.name)
        ).all()
        return [
            {"tenant_id": r[0], "name": r[1], "requests": r[2], "total_tokens": int(r[3]), "cost_usd": round(float(r[4]), 6)}
            for r in rows
        ]

    # --- chat
    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, tenant: Tenant = Depends(get_tenant)):
        tenant_id = tenant.id
        messages = [m.model_dump() for m in body.messages]

        if not body.stream:
            result = await run_completion(tenant_id, messages, body.model, body.max_tokens, "chat")
            return completion_body(result)

        async def event_stream():
            start = time.perf_counter()
            text_parts: list[str] = []
            used: Provider | None = None
            chat_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            try:
                async for provider, chunk in app.state.router.stream(messages, body.model, body.max_tokens):
                    used = provider
                    text_parts.append(chunk)
                    payload = {
                        "id": chat_id, "object": "chat.completion.chunk", "provider": provider.name,
                        "choices": [{"index": 0, "delta": {"content": chunk}}],
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
            except (AllProvidersFailed, Exception) as e:  # noqa: BLE001 - report any failure in-band
                latency = (time.perf_counter() - start) * 1000
                log_usage(tenant_id, "chat", used.name if used else "none", body.model or "-", 0, 0, 0.0, latency, "error")
                yield f"data: {json.dumps({'error': {'message': str(e)}})}\n\n"
                yield "data: [DONE]\n\n"
                return
            text = "".join(text_parts)
            pt = estimate_tokens(" ".join(m["content"] for m in messages))
            ct = estimate_tokens(text)
            cost = used.cost(pt, ct) if used else 0.0
            log_usage(tenant_id, "chat", used.name if used else "none", body.model or (used.default_model if used else "-"),
                      pt, ct, cost, (time.perf_counter() - start) * 1000, "ok")
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # --- RAG
    @app.post("/v1/documents", status_code=201)
    async def upload_document(body: DocumentCreate, tenant: Tenant = Depends(get_tenant), db: Session = Depends(get_db)):
        def _ingest():
            return add_document(
                db, tenant.id, body.filename, body.text, app.state.embedder,
                settings.chunk_size_words, settings.chunk_overlap_words,
            )

        doc, n_chunks = await run_in_threadpool(_ingest)
        return {"document_id": doc.id, "filename": doc.filename, "chunks": n_chunks}

    @app.get("/v1/documents")
    def list_documents(tenant: Tenant = Depends(get_tenant_any), db: Session = Depends(get_db)):
        docs = db.scalars(select(Document).where(Document.tenant_id == tenant.id).order_by(Document.id)).all()
        return [{"document_id": d.id, "filename": d.filename} for d in docs]

    @app.post("/v1/rag/query")
    async def rag_query(body: RagQuery, tenant: Tenant = Depends(get_tenant), db: Session = Depends(get_db)):
        def _retrieve():
            qvec = app.state.embedder.embed([body.question])[0]
            return search(db, tenant.id, qvec, body.top_k, settings.rag_min_score)

        hits = await run_in_threadpool(_retrieve)
        if not hits:
            return {
                "answer": "I don't have enough information in your documents to answer that.",
                "citations": [],
                "usage": None,
            }

        context = "\n\n".join(f"[{i + 1}] ({doc.filename}) {chunk.text}" for i, (chunk, doc, _) in enumerate(hits))
        messages = [
            {
                "role": "system",
                "content": "Answer using ONLY the numbered context below. Cite sources like [1]. "
                "If the context is insufficient, say so.",
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {body.question}"},
        ]
        result = await run_completion(tenant.id, messages, body.model, 512, "rag")
        return {
            "answer": result.text,
            "provider": result.provider,
            "citations": [
                {
                    "ref": i + 1,
                    "document_id": doc.id,
                    "filename": doc.filename,
                    "chunk": chunk.ordinal,
                    "score": round(score, 4),
                    "snippet": chunk.text[:200],
                }
                for i, (chunk, doc, score) in enumerate(hits)
            ],
            "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens},
        }

    # --- tenant usage
    @app.get("/v1/usage")
    def my_usage(tenant: Tenant = Depends(get_tenant_any), db: Session = Depends(get_db)):
        by_provider = db.execute(
            select(
                UsageLog.provider,
                func.count(UsageLog.id),
                func.coalesce(func.sum(UsageLog.prompt_tokens + UsageLog.completion_tokens), 0),
                func.coalesce(func.sum(UsageLog.cost_usd), 0.0),
                func.coalesce(func.avg(UsageLog.latency_ms), 0.0),
            )
            .where(UsageLog.tenant_id == tenant.id, UsageLog.created_at >= month_start())
            .group_by(UsageLog.provider)
        ).all()
        used = tokens_used_this_month(db, tenant.id)
        return {
            "tenant": tenant.name,
            "month_tokens_used": used,
            "monthly_token_quota": tenant.monthly_token_quota,
            "quota_remaining": max(0, tenant.monthly_token_quota - used),
            "rpm_limit": tenant.rpm_limit,
            "by_provider": [
                {"provider": r[0], "requests": r[1], "tokens": int(r[2]), "cost_usd": round(float(r[3]), 6), "avg_latency_ms": round(float(r[4]), 2)}
                for r in by_provider
            ],
        }

    return app
