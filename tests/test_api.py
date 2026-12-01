"""Tests for the web API, with search/ranking and the LLM faked out.

Run:  .venv/bin/pytest tests/test_api.py -q
"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.llm import AllProvidersBusy
from app.resume import Profile

client = TestClient(main.app)
SAMPLE_PDF = Path(__file__).parent / "fixtures" / "sample_resume.pdf"

PROFILE = Profile(headline="Backend developer", experience_level="fresher", years_experience=0.5,
                  target_roles=["Backend Developer", "Data Analyst"], skills=["Python", "Django", "SQL", "Docker"])


def match(title: str) -> dict:
    return {"job_id": title, "title": title, "company": "Acme", "location": "India",
            "apply_url": "https://example.com", "fit_score": 80,
            "reasons": [{"claim": "c", "evidence": "e"}], "gaps": []}


@pytest.fixture
def calls(monkeypatch):
    """Fake find_matches and extract_profile; record what they were asked."""
    seen = {}

    def fake_find(request, query=None):
        seen["request"], seen["query"] = request, query
        return {"matches": [match("Backend Developer"), match("Sales Executive")],
                "checks": {"unknown_job_ids": 0, "ungrounded_reasons_dropped": 0}, "provider": "fake"}

    monkeypatch.setattr(main, "find_matches", fake_find)
    monkeypatch.setattr(main, "extract_profile", lambda text: PROFILE)
    return seen


def test_landing_and_try_pages_are_served():
    landing = client.get("/")
    assert landing.status_code == 200 and 'href="/try"' in landing.text
    page = client.get("/try")
    assert page.status_code == 200 and "Drop your resume" in page.text
    assert client.get("/static/base.css").status_code == 200
    privacy = client.get("/privacy")
    assert privacy.status_code == 200 and "third-party AI services" in privacy.text


def test_text_only_request(calls):
    r = client.post("/api/match", data={"about": "I build APIs in Python"})
    assert r.status_code == 200
    assert calls["query"] == "I build APIs in Python"
    assert len(r.json()["matches"]) == 2


def test_role_field_drives_the_search(calls):
    client.post("/api/match", data={"about": "backend dev", "role": "sales executive"})
    assert calls["query"] == "sales executive"
    assert "Wants sales executive roles only." in calls["request"]
    r = client.post("/api/match", data={"about": "backend dev", "role": "sales executive"})
    assert r.json()["searching_for"] == "sales executive"


def test_resume_upload_builds_profile_and_query(calls):
    with open(SAMPLE_PDF, "rb") as f:
        r = client.post("/api/match", files={"resume": ("cv.pdf", f, "application/pdf")})
    assert r.status_code == 200
    assert r.json()["profile"]["experience_level"] == "fresher"
    assert calls["query"] == "Backend Developer Data Analyst Python Django SQL"


def test_never_is_enforced_in_code(calls):
    r = client.post("/api/match", data={"about": "anything", "never": "sales, data entry"})
    titles = [m["title"] for m in r.json()["matches"]]
    assert titles == ["Backend Developer"]
    assert r.json()["removed_by_never"] == 1
    assert "Never show: sales, data entry." in calls["request"]


def test_empty_form_is_rejected(calls):
    r = client.post("/api/match", data={})
    assert r.status_code == 400


def test_non_pdf_upload_is_rejected(calls):
    r = client.post("/api/match", files={"resume": ("cv.pdf", b"hello", "application/pdf")})
    assert r.status_code == 400 and "PDF" in r.json()["detail"]


def test_busy_providers_give_503(monkeypatch):
    def busy(*a, **k):
        raise AllProvidersBusy("all busy")
    monkeypatch.setattr(main, "find_matches", busy)
    r = client.post("/api/match", data={"about": "python"})
    assert r.status_code == 503 and "try again" in r.json()["detail"]


def test_never_matching_is_whole_word():
    assert main.breaks_never("Sales Executive", ["sales"])
    assert not main.breaks_never("Kit Developer", ["it"])


def test_favicons_are_served_without_caching():
    for path, kind in [("/favicon.svg", "image/svg+xml"), ("/favicon.ico", "image/png"),
                       ("/favicon-32.png", "image/png"), ("/apple-touch-icon.png", "image/png")]:
        r = client.get(path)
        assert r.status_code == 200 and r.headers["content-type"].startswith(kind), path
        assert "no-cache" in r.headers["cache-control"], path
    assert client.get("/not-a-page").status_code == 404


def test_health_is_reachable(monkeypatch):
    """Guards against a catch-all route swallowing /health."""
    class FakeConn:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql):
            return type("R", (), {"fetchone": lambda _s: (3, 2, 2)})()
    monkeypatch.setattr(main, "connect", lambda: FakeConn())
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["jobs"] == 3


def test_unexpected_errors_return_a_clear_message(monkeypatch, capsys):
    def boom(*a, **k):
        raise TypeError("something odd")
    monkeypatch.setattr(main, "find_matches", boom)
    r = TestClient(main.app, raise_server_exceptions=False).post("/api/match", data={"about": "python"})
    assert r.status_code == 500 and "try again" in r.json()["detail"]
    assert "TypeError: something odd" in capsys.readouterr().out  # full error reaches the log
