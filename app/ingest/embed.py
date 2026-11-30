"""Embed every active job that has no embedding yet.

Safe to stop and re-run: each batch is committed, and the import step clears a
job's embedding only when its text changes.

Run:  python -m app.ingest.embed
"""
import numpy as np
import openai

from app.db import connect
from app.embeddings import embed

# Cloudflare rejects requests over a total size (measured: 40 long jobs / 132k chars
# passed, 50 / 153k failed). 32 leaves margin; embed_in_halves() covers the rest.
BATCH = 32
MAX_DESCRIPTION_CHARS = 3000  # ~750 tokens: enough signal, keeps daily usage small


def job_text(title: str, company: str, location: str, tags: list[str], description: str) -> str:
    """What the embedding 'sees'. Title and tags first: they carry the most signal."""
    return (
        f"{title}\nCompany: {company}\nLocation: {location}\n"
        f"Tags: {', '.join(t for t in tags if t)}\n\n{description[:MAX_DESCRIPTION_CHARS]}"
    )


def embed_in_halves(texts: list[str]) -> list[np.ndarray]:
    """Embed a batch; if it's rejected as too large (400), split it and try each half.
    A single text that still fails is a real error and is raised."""
    try:
        return embed(texts)
    except openai.BadRequestError:
        if len(texts) == 1:
            raise
        mid = len(texts) // 2
        return embed_in_halves(texts[:mid]) + embed_in_halves(texts[mid:])


def main() -> None:
    done = 0
    with connect() as conn:
        while True:
            rows = conn.execute(
                """SELECT id, title, company, location, tags, description FROM jobs
                   WHERE active AND embedding IS NULL ORDER BY posted_at DESC LIMIT %s""",
                (BATCH,),
            ).fetchall()
            if not rows:
                break
            vectors = embed_in_halves([job_text(*r[1:]) for r in rows])
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE jobs SET embedding = %s WHERE id = %s",
                    [(v, r[0]) for v, r in zip(vectors, rows)],
                )
            conn.commit()
            done += len(rows)
            print(f"embedded {done}")
    print(f"done: {done} jobs embedded")


if __name__ == "__main__":
    main()
