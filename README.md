# LLM Gateway + RAG Platform

A multi-tenant API gateway that sits in front of LLM providers and adds what
production AI products need: **provider failover, per-tenant auth, rate
limits, token quotas, cost tracking, streaming, and tenant-isolated RAG with
citations.**

```mermaid
flowchart LR
    C[Client / Tenant] -->|Bearer API key| A[Auth + Rate limit + Quota]
    A --> R{Router}
    R -->|primary| P1[OpenAI]
    R -.->|failover| P2[Anthropic]
    R -.->|failover| P3[Local / OpenAI-compatible]
    A --> G[RAG pipeline]
    G --> V[(Chunks + vectors<br/>tenant_id filtered)]
    G --> R
    R --> U[(Usage log:<br/>tokens, cost, latency)]
```

## Features

| Area | What it does |
|---|---|
| Routing | Priority-ordered providers, automatic failover, circuit breaker (skip a dead provider for a cooldown), `provider/model` pinning |
| Streaming | Server-sent events, OpenAI-style chunks; fails over if a provider dies *before* the first token |
| Multi-tenancy | Tenants with hashed API keys (plaintext shown once), per-tenant limits |
| Limits | Sliding-window requests/min (429 + `Retry-After`), monthly token quota (429 `quota_exceeded`) |
| Metering | Every request logs provider, model, tokens, cost, latency, status |
| RAG | Upload text, chunk with overlap, embed, cosine search, answer grounded in context with citations |
| Isolation | Every vector query filters on `tenant_id` in SQL; covered by a leak test |
| Cost control | RAG skips the LLM call entirely when nothing relevant is retrieved |

## Quickstart (no API keys needed)

```bash
pip install -r requirements.txt
cp .env.example .env            # defaults to the offline mock provider
uvicorn app.main:create_app --factory --reload
pytest                          # 24 tests
```

Docker + Postgres: `docker compose up --build`

```bash
# 1. Create a tenant (returns an API key ONCE)
curl -X POST localhost:8000/admin/tenants \
  -H "X-Admin-Token: dev-admin-token" -H "Content-Type: application/json" \
  -d '{"name":"acme","rpm_limit":30,"monthly_token_quota":50000}'

KEY=gw_...   # from the response

# 2. Chat (add "stream": true for SSE)
curl localhost:8000/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'

# 3. RAG: upload, then ask
curl -X POST localhost:8000/v1/documents -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" \
  -d '{"filename":"policy.txt","text":"Refunds are issued within 14 days of purchase."}'
curl -X POST localhost:8000/v1/rag/query -H "Authorization: Bearer $KEY" \
  -H "Content-Type: application/json" -d '{"question":"How long do refunds take?"}'

# 4. Usage
curl localhost:8000/v1/usage -H "Authorization: Bearer $KEY"
curl localhost:8000/admin/usage -H "X-Admin-Token: dev-admin-token"
```

Interactive docs: http://localhost:8000/docs

## Using real providers

```bash
PROVIDER_ORDER=openai,anthropic
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
EMBEDDER=openai        # real semantic retrieval
```

If OpenAI errors or times out, requests transparently fall through to Anthropic.

## Design decisions (good interview material)

- **Fail over only before the first streamed token.** Once bytes have reached the client you can't silently switch providers, so mid-stream failures surface as an in-band error event.
- **Circuit breaker.** After N consecutive failures a provider is skipped for a cooldown, so an outage costs one timeout, not one timeout per request.
- **Quota check vs. usage endpoint.** `/v1/usage` bypasses the quota gate so an over-quota tenant can still see why they're blocked.
- **Own DB session for usage logging.** Streaming responses outlive the request-scoped session.
- **Hashed API keys.** Keys are high-entropy random strings, so SHA-256 is appropriate; a leaked database doesn't leak usable keys.
- **Tenant isolation in the query, not the app layer.** `tenant_id` is denormalized onto chunks so it can't be forgotten behind a join.

## Known limitations / roadmap

- Rate limiter is in-process. For multiple replicas, swap `RateLimiter` for a Redis-backed one (same `check()` interface).
- Vector search is a numpy scan per tenant. Fine for thousands of chunks; move to **pgvector** (`ORDER BY embedding <=> $1`) beyond that.
- Default `hash` embedder is lexical, not semantic. Use `EMBEDDER=openai` for real quality.
- Token counts are estimated (~4 chars/token) when a provider doesn't report usage, and prices are illustrative; set real ones before trusting cost numbers.
- Next features: semantic cache, retrieval evaluation harness (hit rate / answer accuracy), prompt-injection guardrails, audit logs, tenant admin dashboard (Next.js).

## Layout

```
app/
  main.py          routes + app factory
  deps.py          auth, rate limit, quota dependencies
  router.py        failover + circuit breaker
  ratelimit.py     sliding-window limiter
  providers/       mock, openai-compatible, anthropic
  rag/             chunking, embeddings, tenant-filtered search
  db.py            SQLAlchemy models
tests/             units (limiter, chunking, router) + API (auth, limits, RAG isolation, SSE)
```
