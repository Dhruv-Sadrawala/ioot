from fastapi import FastAPI, Query

from app.db import connect
from app.search import Mode, search

app = FastAPI(title="ioot — job matches with reasons")


@app.get("/health")
def health():
    with connect() as conn:
        total, active, embedded = conn.execute(
            """SELECT count(*), count(*) FILTER (WHERE active),
                      count(*) FILTER (WHERE active AND embedding IS NOT NULL) FROM jobs"""
        ).fetchone()
    return {"ok": True, "jobs": total, "active_jobs": active, "embedded_jobs": embedded}


@app.get("/jobs/search")
def search_jobs(
    q: str,
    mode: Mode = "hybrid",
    limit: int = Query(10, ge=1, le=50),
):
    """Hybrid by default; mode=semantic or mode=keyword for comparison."""
    return search(q, mode=mode, limit=limit)
