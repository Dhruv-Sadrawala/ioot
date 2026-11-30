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


def fetch_himalayas(client: httpx.Client, country: str = "India", max_pages: int = 100) -> list[Job]:
    """Remote jobs open to candidates in `country` (20 per page, page-numbered)."""
    jobs = []
    for page_no in range(1, max_pages + 1):
        page = client.get(
            "https://himalayas.app/jobs/api/search",
            params={"country": country, "page": page_no},
        ).json()
        batch = page.get("jobs", [])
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
