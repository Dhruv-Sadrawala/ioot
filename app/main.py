from fastapi import FastAPI

from app.db import connect

app = FastAPI(title="ioot — job matches with reasons")


@app.get("/health")
def health():
    with connect() as conn:
        total, active = conn.execute(
            "SELECT count(*), count(*) FILTER (WHERE active) FROM jobs"
        ).fetchone()
    return {"ok": True, "jobs": total, "active_jobs": active}


@app.get("/jobs/search")
def keyword_search(q: str, limit: int = 10):
    """Keyword half of hybrid search. The embedding half comes next."""
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT id, title, company, location, url,
                   ts_rank(search_tsv, websearch_to_tsquery('simple', %(q)s)) AS score
            FROM jobs
            WHERE active AND search_tsv @@ websearch_to_tsquery('simple', %(q)s)
            ORDER BY score DESC
            LIMIT %(limit)s
            """,
            {"q": q, "limit": limit},
        ).fetchall()
    cols = ["id", "title", "company", "location", "url", "score"]
    return [dict(zip(cols, r)) for r in rows]
