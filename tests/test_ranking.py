"""Tests for ranking. Part 1 tests YOUR function, keep_grounded_reasons().
Part 2 tests rank_jobs() with a fake LLM; it passes once Part 1 works.

Run:  .venv/bin/pytest tests/test_ranking.py -q
"""
from types import SimpleNamespace

from app.llm import LLMResult
from app.ranking import Match, Ranking, Reason, keep_grounded_reasons, normalize, rank_jobs

POSTING = """Senior Backend Engineer
We build APIs with FastAPI and PostgreSQL.
You have 5+ years of Python experience, and you enjoy mentoring."""


# ---------- Part 1: keep_grounded_reasons() (your function) ----------

def test_keeps_reason_whose_quote_is_in_the_posting():
    r = Reason(claim="Uses FastAPI", evidence="We build APIs with FastAPI")
    assert keep_grounded_reasons([r], POSTING) == [r]


def test_drops_reason_whose_quote_is_made_up():
    fake = Reason(claim="Remote friendly", evidence="fully remote with flexible hours")
    assert keep_grounded_reasons([fake], POSTING) == []


def test_ignores_case_punctuation_and_line_breaks():
    r = Reason(claim="Postgres", evidence="FastAPI and PostgreSQL")
    r2 = Reason(claim="Python", evidence="5+ years of python experience")
    assert keep_grounded_reasons([r, r2], POSTING) == [r, r2]


def test_keeps_order_and_filters_mixed_list():
    good1 = Reason(claim="a", evidence="build APIs")
    bad = Reason(claim="b", evidence="Kubernetes on AWS")
    good2 = Reason(claim="c", evidence="enjoy mentoring")
    assert keep_grounded_reasons([good1, bad, good2], POSTING) == [good1, good2]


def test_drops_empty_evidence():
    assert keep_grounded_reasons([Reason(claim="x", evidence=" ... ")], POSTING) == []


def test_normalize_helper():
    assert normalize("  Hello,\n  WORLD!  ") == "hello world"


# ---------- Part 2: rank_jobs() with a fake LLM ----------

JOBS = [
    {"job_id": "j1", "title": "Backend Engineer", "company": "Acme", "location": "India",
     "tags": ["Python"], "description": "Build APIs with FastAPI.", "apply_url": "https://a"},
    {"job_id": "j2", "title": "Data Analyst", "company": "Beta", "location": "Remote",
     "tags": ["SQL"], "description": "Write SQL reports.", "apply_url": "https://b"},
]


def fake_ranker(ranking: Ranking):
    def complete(messages, response_model=None, **kw):
        assert response_model is Ranking
        assert "j1" in messages[0]["content"]  # candidates are in the prompt
        return LLMResult("fake", "m", SimpleNamespace(content=None), parsed=ranking)
    return complete


def test_rank_jobs_sorts_and_filters():
    ranking = Ranking(matches=[
        Match(job_id="j2", fit_score=40, reasons=[Reason(claim="SQL", evidence="Write SQL reports")], gaps=[]),
        Match(job_id="j1", fit_score=90, reasons=[Reason(claim="FastAPI", evidence="APIs with FastAPI")], gaps=["5+ years"]),
        Match(job_id="j9", fit_score=99, reasons=[Reason(claim="x", evidence="x")], gaps=[]),  # invented id
    ])
    out = rank_jobs("python backend", JOBS, complete=fake_ranker(ranking))
    assert [m["job_id"] for m in out["matches"]] == ["j1", "j2"]
    assert out["matches"][0]["apply_url"] == "https://a"
    assert out["checks"]["unknown_job_ids"] == 1


def test_rank_jobs_drops_job_with_only_invented_reasons():
    ranking = Ranking(matches=[
        Match(job_id="j1", fit_score=95, reasons=[Reason(claim="Remote", evidence="fully remote team")], gaps=[]),
    ])
    out = rank_jobs("python", JOBS, complete=fake_ranker(ranking))
    assert out["matches"] == []
    assert out["checks"]["ungrounded_reasons_dropped"] == 1


def test_match_without_gaps_is_accepted():
    """Groq sometimes omits 'gaps'; that must not fail the whole ranking."""
    r = Ranking.model_validate_json(
        '{"matches": [{"job_id": "j1", "fit_score": 80, '
        '"reasons": [{"claim": "a", "evidence": "b"}]}]}')
    assert r.matches[0].gaps == []
