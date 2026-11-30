"""Ranking with reasons: an LLM reads candidate jobs and explains each match,
and every reason must quote the posting as evidence.

    search (top 20) ──► LLM ranks + writes reasons with quotes ──► evidence check ──► top 5

Why the evidence check: models sometimes invent plausible-sounding reasons.
We don't trust a reason unless its quote really appears in the posting.

Run the tests:  .venv/bin/pytest tests/test_ranking.py -q
"""
import re

from pydantic import BaseModel, Field

from app import llm

# Text per job sent to the ranker. Groq's free tier caps a request at 8,000 tokens;
# at 1,200 chars the 20-job prompt was ~9,200 tokens and every Groq failover failed
# (found by evals). 700 chars keeps it near 6,000.
CANDIDATE_CHARS = 700


class Reason(BaseModel):
    claim: str = Field(description="Why this job fits the person, in plain words")
    evidence: str = Field(description="An exact quote copied from the job posting that supports the claim")


class Match(BaseModel):
    job_id: str
    fit_score: int = Field(ge=0, le=100, description="How well the job fits the person, 0-100")
    reasons: list[Reason] = Field(description="1-3 reasons it fits, each backed by a quote")
    # Default []: in evals Groq sometimes left "gaps" out of one match, and that one
    # missing field failed the whole ranking. Missing gaps just means none listed.
    gaps: list[str] = Field(default_factory=list,
                            description="Requirements the person may not meet, or [] if none")


class Ranking(BaseModel):
    matches: list[Match]


RANKER_PROMPT = """You rank job postings for one person.

The person wants: {request}

For the {k} best-fitting jobs below, give:
- fit_score 0-100 (90+ only if it clearly matches role, skills and level)
- 1-3 reasons. Each reason's evidence MUST be copied word for word from that job's
  text, a short phrase of 3-15 words. Never paraphrase the evidence.
- gaps: requirements the person may not meet (seniority, years, missing skills)

The person's stated preferences outrank their background. A job that breaks a
preference (a role type they excluded, or not the role type they asked for) gets
fit_score below 30, or skip it.

Skip jobs that clearly don't fit. Use only the job_ids given. It's fine to return
fewer than {k} jobs, or none, if few fit.

Jobs:
{jobs}
"""


def job_text(job: dict) -> str:
    """The text the ranker sees for one job; evidence quotes are checked against it."""
    tags = ", ".join(t for t in job.get("tags", []) if t)
    return (f"{job['title']} at {job['company']} ({job['location']})\n"
            f"Tags: {tags}\n{job['description'][:CANDIDATE_CHARS]}")


def normalize(text: str) -> str:
    """Lowercase, drop punctuation, squash whitespace, so a quote still matches if the
    model changed a comma or a line break, but not if it changed the words."""
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(text.split())


def keep_grounded_reasons(reasons: list[Reason], source_text: str) -> list[Reason]:
    """>>> YOUR PART <<<  Keep only the reasons whose evidence really appears in the job.

    reasons:      what the LLM said, e.g. [Reason(claim="Uses FastAPI", evidence="build APIs with FastAPI")]
    source_text:  the job text the LLM was shown

    A reason is grounded if normalize(reason.evidence) is found inside
    normalize(source_text). Return the grounded ones, in their original order.
    Also drop a reason whose evidence is empty after normalizing.
    """
        # Clean up the posting once: lowercase, no punctuation, single spaces
    posting = normalize(source_text)

    kept = []
    for reason in reasons:
        quote = normalize(reason.evidence)
        # Keep the reason only if its quote isn't empty AND really appears in the posting
        if quote and quote in posting:
            kept.append(reason)
    return kept


def rank_jobs(request: str, jobs: list[dict], k: int = 5,
              complete=llm.complete) -> dict:
    """Rank `jobs` for `request`; return the top k matches with verified reasons.

    Also returns counts of what the checks threw away; evals use them to measure
    how often the model invents job ids or quotes.
    """
    by_id = {j["job_id"]: j for j in jobs}
    texts = {jid: job_text(j) for jid, j in by_id.items()}
    listing = "\n\n".join(f"[job_id: {jid}]\n{t}" for jid, t in texts.items())

    result = complete(
        [{"role": "user", "content": RANKER_PROMPT.format(request=request, k=k, jobs=listing)}],
        response_model=Ranking,
    )

    matches, unknown_ids, dropped_reasons = [], 0, 0
    for m in result.parsed.matches:
        if m.job_id not in by_id:          # model invented a job id
            unknown_ids += 1
            continue
        grounded = keep_grounded_reasons(m.reasons, texts[m.job_id])
        dropped_reasons += len(m.reasons) - len(grounded)
        if not grounded:                   # no verifiable reason left: don't recommend it
            continue
        job = by_id[m.job_id]
        matches.append({
            "job_id": m.job_id, "title": job["title"], "company": job["company"],
            "location": job["location"], "apply_url": job["apply_url"],
            "fit_score": m.fit_score,
            "reasons": [r.model_dump() for r in grounded],
            "gaps": m.gaps,
        })

    matches.sort(key=lambda x: x["fit_score"], reverse=True)
    return {
        "matches": matches[:k],
        "checks": {"unknown_job_ids": unknown_ids, "ungrounded_reasons_dropped": dropped_reasons},
        "provider": result.provider,
    }
