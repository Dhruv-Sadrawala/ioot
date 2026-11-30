"""Embeddings via Cloudflare Workers AI (bge-m3), through its OpenAI-compatible API.

One model for both documents and queries, never mixed: vectors from different
models live in different spaces, so mixing them would silently break search.

Why Cloudflare, not Gemini: Gemini's free tier allows 1,000 embedded texts a day,
and every search query costs one. Cloudflare's free 10,000 Neurons a day cover
roughly 9M tokens of bge-m3, several full re-embeds of the whole jobs table.
"""
import numpy as np
import openai

from app.config import settings

_client: openai.OpenAI | None = None


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        if not (settings.cf_account_id and settings.cf_api_token):
            raise RuntimeError("Set CF_ACCOUNT_ID and CF_API_TOKEN in .env")
        _client = openai.OpenAI(
            api_key=settings.cf_api_token,
            base_url=f"https://api.cloudflare.com/client/v4/accounts/{settings.cf_account_id}/ai/v1",
            max_retries=3,  # SDK backs off on 429s and 5xx
            timeout=30,
        )
    return _client


def embed(texts: list[str]) -> list[np.ndarray]:
    res = _get_client().embeddings.create(model=settings.embedding_model, input=texts)
    vecs = [np.asarray(d.embedding, dtype=np.float32) for d in sorted(res.data, key=lambda d: d.index)]
    if vecs and len(vecs[0]) != settings.embedding_dim:
        raise ValueError(f"Expected {settings.embedding_dim} dims, got {len(vecs[0])}")
    # Unit length, so cosine distance behaves the same for every vector.
    return [v / np.linalg.norm(v) for v in vecs]


def embed_query(text: str) -> np.ndarray:
    return embed([text])[0]
