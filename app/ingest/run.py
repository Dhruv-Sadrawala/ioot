"""Daily refresh: fetch every source, upsert jobs, retire ones that disappeared.

Run:  python -m app.ingest.run
"""
import httpx

from app.db import connect, init_schema
from app.ingest.sources import SOURCES, Job

UPSERT = """
INSERT INTO jobs (id, source, title, company, location, remote, tags, description,
                  url, posted_at, content_hash, fetched_at, active)
VALUES (%(id)s, %(source)s, %(title)s, %(company)s, %(location)s, %(remote)s, %(tags)s,
        %(description)s, %(url)s, %(posted_at)s, %(content_hash)s, now(), true)
ON CONFLICT (id) DO UPDATE SET
    title = EXCLUDED.title, company = EXCLUDED.company, location = EXCLUDED.location,
    remote = EXCLUDED.remote, tags = EXCLUDED.tags, description = EXCLUDED.description,
    url = EXCLUDED.url, posted_at = EXCLUDED.posted_at, fetched_at = now(), active = true,
    -- Text changed: drop the old embedding so the embed step redoes it.
    embedding = CASE WHEN jobs.content_hash = EXCLUDED.content_hash THEN jobs.embedding END,
    content_hash = EXCLUDED.content_hash
"""


# If a run sees far fewer jobs than are active now, the fetch was probably partial
# (rate limit, API hiccup), not a mass delisting: keep yesterday's jobs active.
MIN_SHARE_TO_RETIRE = 0.7


def should_retire(fetched: int, active_now: int) -> bool:
    return active_now == 0 or fetched >= MIN_SHARE_TO_RETIRE * active_now


def save(source: str, jobs: list[Job]) -> None:
    with connect() as conn:
        with conn.cursor() as cur:
            active_now = cur.execute(
                "SELECT count(*) FROM jobs WHERE source = %s AND active", (source,)
            ).fetchone()[0]
            cur.executemany(UPSERT, [vars(j) for j in jobs])
            if should_retire(len(jobs), active_now):
                # Anything from this source we didn't see today is no longer listed.
                cur.execute(
                    "UPDATE jobs SET active = false WHERE source = %s AND NOT (id = ANY(%s))",
                    (source, [j.id for j in jobs]),
                )
            else:
                print(f"{source}: fetched {len(jobs)} but {active_now} are active; "
                      f"looks partial, so nothing was retired")
        conn.commit()


def main() -> int:
    """Returns the number of sources that failed (the exit code), so a scheduled run
    goes red instead of quietly succeeding with stale data."""
    init_schema()
    failed = 0
    with httpx.Client(timeout=30, headers={"User-Agent": "ioot-job-matcher"}) as client:
        for name, fetch in SOURCES.items():
            try:
                jobs = fetch(client)
            except Exception as e:  # one broken source shouldn't stop the others
                print(f"{name}: failed ({e})")
                failed += 1
                continue
            # Same job can appear twice in a feed; keep the last copy.
            jobs = list({j.id: j for j in jobs}.values())
            save(name, jobs)
            print(f"{name}: {len(jobs)} jobs")
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
