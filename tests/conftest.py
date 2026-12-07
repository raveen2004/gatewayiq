import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

ADMIN = {"X-Admin-Token": "admin"}


@pytest.fixture
def make_client():
    def _make(providers=None, **settings_kw):
        settings = Settings(database_url="sqlite://", admin_token="admin", _env_file=None, **settings_kw)
        return TestClient(create_app(settings, providers=providers))

    return _make


def create_tenant(client, name="acme", **kw) -> str:
    r = client.post("/admin/tenants", json={"name": name, **kw}, headers=ADMIN)
    assert r.status_code == 201, r.text
    return r.json()["api_key"]


def auth(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"}


CHAT = {"messages": [{"role": "user", "content": "hello gateway"}]}
