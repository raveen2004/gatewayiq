from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration comes from environment variables (see .env.example)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./gateway.db"
    admin_token: str = "dev-admin-token"

    # Comma-separated, in priority order. First healthy provider wins.
    provider_order: str = "mock"
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"

    # Defaults applied to newly created tenants.
    default_rpm: int = 60
    default_monthly_token_quota: int = 100_000

    # Circuit breaker for providers.
    breaker_failure_threshold: int = 3
    breaker_cooldown_seconds: float = 30.0

    # RAG
    embedder: str = "hash"  # "hash" (offline, deterministic) or "openai"
    embedding_dim: int = 256
    chunk_size_words: int = 120
    chunk_overlap_words: int = 20
    rag_min_score: float = 0.05

    @property
    def provider_names(self) -> list[str]:
        return [p.strip() for p in self.provider_order.split(",") if p.strip()]
