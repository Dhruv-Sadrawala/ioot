"""The tools the agent can call. Each wraps code we already have.

The `description` and parameter descriptions are prompts: the model reads them to
decide when and how to call each tool, so they're worth writing carefully.
"""
from app.agent import Tool
from app.db import connect
from app.search import search

DESCRIPTION_CHARS = 1500  # enough for the model to judge fit, without flooding its context


def search_jobs(query: str, limit: int = 8) -> dict:
    out = search(query, mode="hybrid", limit=min(limit, 15))
    return {
        "warning": out["warning"],
        "jobs": [
            {"job_id": j["id"], "title": j["title"], "company": j["company"],
             "location": j["location"]}
            for j in out["results"]
        ],
    }


MAX_JOBS_PER_CALL = 5


def get_jobs(job_ids: list[str]) -> dict:
    """Several jobs in one call: each LLM round trip is slow, so checking 3 jobs
    should cost one step of the agent loop, not three."""
    job_ids = job_ids[:MAX_JOBS_PER_CALL]
    with connect() as conn:
        rows = conn.execute(
            """SELECT id, title, company, location, tags, description, url, source
               FROM jobs WHERE id = ANY(%s)""",
            (job_ids,),
        ).fetchall()
    found = {
        r[0]: {
            "job_id": r[0], "title": r[1], "company": r[2], "location": r[3],
            "tags": [t for t in r[4] if t][:12],
            "description": r[5][:DESCRIPTION_CHARS],
            "apply_url": r[6], "source": r[7],  # sources require a link back
        }
        for r in rows
    }
    return {
        "jobs": [found[i] for i in job_ids if i in found],
        "not_found": [i for i in job_ids if i not in found],
    }


SEARCH_JOBS = Tool(
    name="search_jobs",
    description=(
        "Search live remote job postings open to candidates in India. Returns job ids, "
        "titles, companies and locations. Write the query as the role and key skills, "
        "e.g. 'python backend engineer fastapi'. Call it again with a different query "
        "if the results don't fit."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Role and skills to search for"},
            "limit": {"type": "integer", "description": "How many jobs, 1-15 (default 8)"},
        },
        "required": ["query"],
    },
    fn=search_jobs,
)

GET_JOBS = Tool(
    name="get_jobs",
    description=(
        "Get full details (tags, description, apply link) for up to 5 jobs at once, "
        "by job_id from search_jobs. Ask for all the jobs you want to check in ONE call. "
        "Use it before claiming why a job fits."
    ),
    parameters={
        "type": "object",
        "properties": {"job_ids": {"type": "array", "items": {"type": "string"},
                                   "description": "Up to 5 job_ids from search_jobs"}},
        "required": ["job_ids"],
    },
    fn=get_jobs,
)

ALL_TOOLS = [SEARCH_JOBS, GET_JOBS]
