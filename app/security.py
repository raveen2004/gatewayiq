import hashlib
import secrets

KEY_PREFIX = "gw_"


def generate_api_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    """API keys are high-entropy random strings, so a fast hash is appropriate.
    Only the hash is stored; the plaintext key is shown once at creation."""
    return hashlib.sha256(key.encode()).hexdigest()
