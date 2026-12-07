import json

from app.providers import MockProvider

from .conftest import ADMIN, CHAT, auth, create_tenant


def test_admin_requires_token(make_client):
    c = make_client()
    assert c.post("/admin/tenants", json={"name": "x"}).status_code == 401
    assert c.post("/admin/tenants", json={"name": "x"}, headers={"X-Admin-Token": "wrong"}).status_code == 401


def test_duplicate_tenant_name_conflicts(make_client):
    c = make_client()
    create_tenant(c, "dup")
    assert c.post("/admin/tenants", json={"name": "dup"}, headers=ADMIN).status_code == 409


def test_chat_requires_valid_key(make_client):
    c = make_client()
    assert c.post("/v1/chat/completions", json=CHAT).status_code == 401
    assert c.post("/v1/chat/completions", json=CHAT, headers=auth("gw_bogus")).status_code == 401


def test_chat_completion_and_usage_logging(make_client):
    c = make_client()
    key = create_tenant(c)
    r = c.post("/v1/chat/completions", json=CHAT, headers=auth(key))
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["message"]["content"].startswith("[mock]")
    assert body["usage"]["total_tokens"] > 0

    usage = c.get("/v1/usage", headers=auth(key)).json()
    assert usage["month_tokens_used"] == body["usage"]["total_tokens"]
    assert usage["by_provider"][0]["provider"] == "mock" and usage["by_provider"][0]["requests"] == 1


def test_failover_through_api(make_client):
    bad, good = MockProvider("bad", fail=True), MockProvider("good")
    c = make_client(providers=[bad, good])
    key = create_tenant(c)
    r = c.post("/v1/chat/completions", json=CHAT, headers=auth(key))
    assert r.status_code == 200 and r.json()["provider"] == "good"


def test_502_when_all_providers_down(make_client):
    c = make_client(providers=[MockProvider("a", fail=True)])
    key = create_tenant(c)
    r = c.post("/v1/chat/completions", json=CHAT, headers=auth(key))
    assert r.status_code == 502 and r.json()["detail"]["code"] == "all_providers_failed"


def test_rate_limit_returns_429_with_retry_after(make_client):
    c = make_client()
    key = create_tenant(c, rpm_limit=2)
    assert c.post("/v1/chat/completions", json=CHAT, headers=auth(key)).status_code == 200
    assert c.post("/v1/chat/completions", json=CHAT, headers=auth(key)).status_code == 200
    r = c.post("/v1/chat/completions", json=CHAT, headers=auth(key))
    assert r.status_code == 429
    assert r.json()["detail"]["code"] == "rate_limited"
    assert int(r.headers["Retry-After"]) > 0


def test_rate_limits_are_isolated_per_tenant(make_client):
    c = make_client()
    a = create_tenant(c, "a", rpm_limit=1)
    b = create_tenant(c, "b", rpm_limit=1)
    assert c.post("/v1/chat/completions", json=CHAT, headers=auth(a)).status_code == 200
    assert c.post("/v1/chat/completions", json=CHAT, headers=auth(a)).status_code == 429
    assert c.post("/v1/chat/completions", json=CHAT, headers=auth(b)).status_code == 200


def test_monthly_quota_enforced_but_usage_still_readable(make_client):
    c = make_client()
    key = create_tenant(c, monthly_token_quota=1)
    assert c.post("/v1/chat/completions", json=CHAT, headers=auth(key)).status_code == 200
    r = c.post("/v1/chat/completions", json=CHAT, headers=auth(key))
    assert r.status_code == 429 and r.json()["detail"]["code"] == "quota_exceeded"
    usage = c.get("/v1/usage", headers=auth(key))
    assert usage.status_code == 200 and usage.json()["quota_remaining"] == 0


def test_streaming_sse(make_client):
    c = make_client()
    key = create_tenant(c)
    with c.stream("POST", "/v1/chat/completions", json={**CHAT, "stream": True}, headers=auth(key)) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        lines = [ln for ln in r.iter_lines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    text = "".join(json.loads(ln[6:])["choices"][0]["delta"]["content"] for ln in lines[:-1])
    assert "hello gateway" in text
    # streamed requests are metered too
    assert c.get("/v1/usage", headers=auth(key)).json()["month_tokens_used"] > 0


def test_streaming_failover_before_first_token(make_client):
    c = make_client(providers=[MockProvider("bad", fail=True), MockProvider("good")])
    key = create_tenant(c)
    with c.stream("POST", "/v1/chat/completions", json={**CHAT, "stream": True}, headers=auth(key)) as r:
        lines = [ln for ln in r.iter_lines() if ln.startswith("data: ")]
    assert json.loads(lines[0][6:])["provider"] == "good"


# ---------------- RAG
DOC = "The launch codes are swordfish. Rotate them every quarter and never email them."


def test_rag_returns_cited_answer(make_client):
    c = make_client()
    key = create_tenant(c)
    r = c.post("/v1/documents", json={"filename": "ops.txt", "text": DOC}, headers=auth(key))
    assert r.status_code == 201 and r.json()["chunks"] == 1
    q = c.post("/v1/rag/query", json={"question": "What are the launch codes?"}, headers=auth(key))
    assert q.status_code == 200
    body = q.json()
    assert body["citations"] and body["citations"][0]["filename"] == "ops.txt"
    assert "swordfish" in body["citations"][0]["snippet"]


def test_rag_tenant_isolation(make_client):
    c = make_client()
    a = create_tenant(c, "tenant-a")
    b = create_tenant(c, "tenant-b")
    c.post("/v1/documents", json={"filename": "secret.txt", "text": DOC}, headers=auth(a))

    leak = c.post("/v1/rag/query", json={"question": "What are the launch codes?"}, headers=auth(b)).json()
    assert leak["citations"] == []
    assert "swordfish" not in json.dumps(leak)
    assert c.get("/v1/documents", headers=auth(b)).json() == []
    assert len(c.get("/v1/documents", headers=auth(a)).json()) == 1


def test_rag_with_no_context_skips_llm_call(make_client):
    provider = MockProvider()
    c = make_client(providers=[provider])
    key = create_tenant(c)
    r = c.post("/v1/rag/query", json={"question": "anything?"}, headers=auth(key))
    assert r.status_code == 200 and r.json()["citations"] == []
    assert provider.calls == 0  # no wasted spend when there is nothing to ground on


def test_admin_usage_aggregates_per_tenant(make_client):
    c = make_client()
    key = create_tenant(c, "metered")
    c.post("/v1/chat/completions", json=CHAT, headers=auth(key))
    rows = c.get("/admin/usage", headers=ADMIN).json()
    row = next(r for r in rows if r["name"] == "metered")
    assert row["requests"] == 1 and row["total_tokens"] > 0
