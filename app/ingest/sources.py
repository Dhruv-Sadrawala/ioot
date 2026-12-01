"""Fetch postings from free job APIs and normalise them to one shape.

Terms we follow:
- Remotive: link back to the job URL, name Remotive as the source, call at most ~4 times a day.
- Himalayas: link back to the job URL.
"""
import hashlib
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx
from bs4 import BeautifulSoup


@dataclass
class Job:
    id: str
    source: str
    title: str
    company: str
    location: str
    remote: bool
    tags: list[str]
    description: str
    url: str
    posted_at: datetime | None
    content_hash: str = field(init=False)

    def __post_init__(self):
        text = f"{self.title}\n{self.company}\n{self.location}\n{self.description}"
        self.content_hash = hashlib.sha256(text.encode()).hexdigest()


def html_to_text(html: str) -> str:
    return BeautifulSoup(html or "", "html.parser").get_text(" ", strip=True)


def fetch_remotive(client: httpx.Client) -> list[Job]:
    data = client.get("https://remotive.com/api/remote-jobs").json()
    return [
        Job(
            id=f"remotive:{j['id']}",
            source="remotive",
            title=j["title"].strip(),
            company=j["company_name"].strip(),
            location=j.get("candidate_required_location") or "Remote",
            remote=True,
            tags=[j["category"], *j.get("tags", [])] if j.get("category") else j.get("tags", []),
            description=html_to_text(j["description"]),
            url=j["url"],
            posted_at=datetime.fromisoformat(j["publication_date"]).replace(tzinfo=timezone.utc),
        )
        for j in data["jobs"]
    ]


def get_page(client: httpx.Client, url: str, params: dict, attempts: int = 4) -> dict:
    """GET a JSON page, retrying rate limits and server errors with backoff.
    Raises if it still fails, so a partial fetch is never mistaken for a full one."""
    for attempt in range(attempts):
        resp = client.get(url, params=params)
        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt == attempts - 1:
                resp.raise_for_status()
            wait = int(resp.headers.get("retry-after", 0) or 0) or 5 * 2 ** attempt
            time.sleep(min(wait, 60))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("unreachable")


def fetch_himalayas(client: httpx.Client, country: str = "India", max_pages: int = 100) -> list[Job]:
    """Remote jobs open to candidates in `country` (20 per page, page-numbered)."""
    jobs = []
    for page_no in range(1, max_pages + 1):
        page = get_page(client, "https://himalayas.app/jobs/api/search",
                        {"country": country, "page": page_no})
        if "jobs" not in page:
            # An error body isn't "the last page". Stopping here would look like a
            # complete fetch and retire every job we didn't reach.
            raise RuntimeError(f"himalayas page {page_no}: unexpected response {str(page)[:120]}")
        batch = page["jobs"]
        for j in batch:
            restrictions = j.get("locationRestrictions") or []
            jobs.append(Job(
                id=f"himalayas:{j['guid']}",
                source="himalayas",
                title=j["title"].strip(),
                company=j["companyName"].strip(),
                location=", ".join(restrictions) or "Worldwide",
                remote=True,
                tags=[*j.get("parentCategories", []), *j.get("categories", []),
                      *j.get("seniority", []), j.get("employmentType") or ""],
                description=html_to_text(j["description"]),
                url=j["applicationLink"],
                posted_at=datetime.fromtimestamp(int(j["pubDate"]), tz=timezone.utc),
            ))
        if len(batch) < 20:
            break
        time.sleep(1)  # be polite to a free API
    return jobs


SOURCES = {"remotive": fetch_remotive, "himalayas": fetch_himalayas}
