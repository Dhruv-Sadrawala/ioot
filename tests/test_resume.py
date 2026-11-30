"""Tests for resume parsing. Part 1 tests YOUR function, profile_to_request().

Run:  .venv/bin/pytest tests/test_resume.py -q
"""
from types import SimpleNamespace

import pytest

from app.llm import LLMResult
from app.resume import Profile, extract_profile, pdf_to_text, profile_to_request

PROFILE = Profile(
    headline="AI software engineering intern with full-stack experience",
    experience_level="fresher",
    years_experience=0.5,
    target_roles=["AI Engineer", "Backend Developer"],
    skills=["Python", "FastAPI", "SQL"],
    domains=["healthtech"],
    education="M.Sc. IT",
)


# ---------- Part 1: profile_to_request() (your function) ----------

def test_request_has_every_part_in_order():
    text = profile_to_request(PROFILE, "remote only, no sales")
    assert text == (
        "AI software engineering intern with full-stack experience. "
        "Level: fresher (0.5 years). "
        "Looking for: AI Engineer, Backend Developer. "
        "Skills: Python, FastAPI, SQL. "
        "Domains: healthtech. "
        "Preferences: remote only, no sales"
    )


def test_no_domains_and_no_preferences_are_left_out():
    p = PROFILE.model_copy(update={"domains": []})
    text = profile_to_request(p)
    assert "Domains" not in text and "Preferences" not in text
    assert text.endswith("Skills: Python, FastAPI, SQL.")


def test_only_first_ten_skills():
    p = PROFILE.model_copy(update={"skills": [f"s{i}" for i in range(15)]})
    text = profile_to_request(p)
    assert "s9" in text and "s10" not in text


def test_headline_already_ending_in_full_stop_isnt_doubled():
    p = PROFILE.model_copy(update={"headline": "Backend developer."})
    assert profile_to_request(p).startswith("Backend developer. Level:")


# ---------- Part 2: the parts around it ----------

def test_extract_profile_uses_structured_output():
    def fake(messages, response_model=None, **kw):
        assert response_model is Profile
        assert "Jane builds APIs" in messages[0]["content"]
        return LLMResult("fake", "m", SimpleNamespace(content=None), parsed=PROFILE)
    assert extract_profile("Jane builds APIs", complete=fake) == PROFILE


def test_unreadable_pdf_gives_a_clear_error():
    from pypdf import PdfWriter
    import io
    buf = io.BytesIO()
    w = PdfWriter(); w.add_blank_page(width=200, height=200); w.write(buf)
    with pytest.raises(ValueError, match="scanned"):
        pdf_to_text(buf.getvalue())
