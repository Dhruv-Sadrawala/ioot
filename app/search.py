"""Hybrid job search: meaning (embeddings) + exact words (Postgres full-text).

Why both:
- Embeddings find "backend engineer" for "server-side developer", but can blur
  specific terms like "FastAPI" or "Kubernetes".
- Keywords nail specific terms, but miss synonyms and paraphrases.

Each side returns its own ranked list; Reciprocal Rank Fusion (RRF) merges them.
RRF uses only rank positions, so the two sides' very different score scales
(cosine distance vs ts_rank) never need to be compared.

modes: "semantic", "keyword", "hybrid" — kept separate so evals can compare them.
"""
import re
from typing import Literal

import psycopg

from app.db import connect
from app.embeddings import embed_query

Mode = Literal["semantic", "keyword", "hybrid"]
RRF_K = 60  # standard constant; damps the gap between rank 1 and rank 2


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse ranked id lists: score(id) = sum over lists of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, job_id in enumerate(ranking, start=1):
            scores[job_id] = scores.get(job_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def to_or_query(text: str) -> str:
    """'Python backend jobs' -> 'python | backend | jobs'.
    OR, not AND: a chat-style query rarely has every word in one posting.
    ts_rank still scores postings that match more words higher."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return " | ".join(words)


def semantic_ids(conn: psycopg.Connection, query: str, limit: int) -> list[str]:
    qvec = embed_query(query)
    rows = conn.execute(
        """SELECT id FROM jobs WHERE active AND embedding IS NOT NULL
           ORDER BY embedding <=> %s LIMIT %s""",
        (qvec, limit),
    ).fetchall()
    return [r[0] for r in rows]


def keyword_ids(conn: psycopg.Connection, query: str, limit: int) -> list[str]:
    tsq = to_or_query(query)
    if not tsq:
        return []
    rows = conn.execute(
        """SELECT id FROM jobs, to_tsquery('english', %(q)s) q
           WHERE active AND search_tsv @@ q
           ORDER BY ts_rank(search_tsv, q) DESC LIMIT %(limit)s""",
        {"q": tsq, "limit": limit},
    ).fetchall()
    return [r[0] for r in rows]


def search(query: str, mode: Mode = "hybrid", limit: int = 10, pool: int = 50) -> dict:
    """Return the top `limit` jobs. `pool` is how deep each side looks before fusing.

    If the embedding service fails, fall back to keyword-only results and say so in
    `warning`, rather than failing the whole search.
    """
    used, warning = mode, None
    with connect() as conn:
        sem: list[str] = []
        if mode in ("semantic", "hybrid"):
            try:
                sem = semantic_ids(conn, query, pool)
            except Exception as e:
                used, warning = "keyword", f"semantic search unavailable ({type(e).__name__}); keyword results only"
        kw = keyword_ids(conn, query, pool) if used in ("keyword", "hybrid") else []

        if used == "hybrid":
            ranked = rrf([sem, kw])[:limit]
        else:
            only = sem or kw
            ranked = [(i, 1.0 / (RRF_K + r)) for r, i in enumerate(only[:limit], start=1)]
        if not ranked:
            return {"mode": mode, "used": used, "warning": warning, "results": []}

        ids = [i for i, _ in ranked]
        rows = conn.execute(
            """SELECT id, title, company, location, url, source FROM jobs
               WHERE id = ANY(%s)""",
            (ids,),
        ).fetchall()

    by_id = {r[0]: r for r in rows}
    sem_rank = {i: n for n, i in enumerate(sem, start=1)}
    kw_rank = {i: n for n, i in enumerate(kw, start=1)}
    results = [
        {
            "id": i, "title": by_id[i][1], "company": by_id[i][2], "location": by_id[i][3],
            "url": by_id[i][4], "source": by_id[i][5], "score": round(score, 5),
            # Where each side ranked it (None = not in that side's top `pool`).
            # Useful for debugging and evals: shows which half found the job.
            "semantic_rank": sem_rank.get(i), "keyword_rank": kw_rank.get(i),
        }
        for i, score in ranked
        if i in by_id
    ]
    return {"mode": mode, "used": used, "warning": warning, "results": results}
