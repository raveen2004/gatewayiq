import hashlib
import re

import httpx
import numpy as np


class HashEmbedder:
    """Offline, deterministic bag-of-words embedder (feature hashing).

    Not semantic like a neural model, but needs no network or API key, so the
    whole RAG pipeline runs and is testable anywhere. Swap in OpenAIEmbedder
    for real semantic retrieval.
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in re.findall(r"\w+", text.lower()):
                h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "big")
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class OpenAIEmbedder:
    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1", model: str = "text-embedding-3-small"):
        self.api_key, self.base_url, self.model = api_key, base_url.rstrip("/"), model

    def embed(self, texts: list[str]) -> np.ndarray:
        r = httpx.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": texts},
            timeout=30.0,
        )
        r.raise_for_status()
        vecs = np.array([d["embedding"] for d in r.json()["data"]], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms
