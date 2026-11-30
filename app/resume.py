"""Resume upload: PDF -> text -> structured Profile -> a request for find_matches.

    resume.pdf ──pypdf──► plain text ──LLM (structured output)──► Profile ──► request text

Privacy: ioot doesn't save the resume, but its text is sent to the LLM provider
(Gemini, or Groq on failover) to build the Profile, and Gemini's free tier may
use inputs to improve Google's products. The /try page says so. The Profile deliberately has no name, email or phone: matching
doesn't need them.

Run the tests:  .venv/bin/pytest tests/test_resume.py -q
"""
import io
from typing import Literal

from pydantic import BaseModel, Field
from pypdf import PdfReader

from app import llm

MAX_RESUME_CHARS = 12_000  # a long 2-page resume; keeps the request small


class Profile(BaseModel):
    headline: str = Field(description="One line summary, e.g. 'AI software engineering intern with full-stack experience'")
    experience_level: Literal["student", "fresher", "junior", "mid", "senior"] = Field(
        description="student: still studying, no job yet; fresher: graduated or interning, under 1 year; "
                    "junior: 1-3 years; mid: 3-6 years; senior: 6+ years")
    years_experience: float = Field(description="Total years of professional work, internships included; 0 if none")
    target_roles: list[str] = Field(description="Job titles this person fits best, most likely first, max 5")
    skills: list[str] = Field(description="Technical skills actually used in their work or projects, strongest first, max 15")
    domains: list[str] = Field(default_factory=list, description="Industries they have worked in, e.g. 'healthtech'")
    education: str = Field(default="", description="Highest degree and field, e.g. 'M.Sc. Information Technology (in progress)'")


PROFILE_PROMPT = """Read this resume and extract a matching profile.

Rules:
- Use only what the resume says. Don't guess skills it doesn't show.
- Rank skills by evidence: used at work or in a project beats only listed.
- Don't include the person's name, email, phone or address.

Resume:
{text}
"""


def pdf_to_text(data: bytes) -> str:
    """Plain text from a PDF's bytes. Scanned (image-only) PDFs have no text layer
    and come back empty; we report that rather than guess."""
    reader = PdfReader(io.BytesIO(data))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    text = " ".join(text.split())  # PDFs split lines mid-sentence; squash whitespace
    if len(text) < 200:
        raise ValueError("Couldn't read text from this PDF (is it a scanned image?). "
                         "Try a text-based PDF, or describe yourself in words instead.")
    return text[:MAX_RESUME_CHARS]


def extract_profile(resume_text: str, complete=llm.complete) -> Profile:
    result = complete(
        [{"role": "user", "content": PROFILE_PROMPT.format(text=resume_text)}],
        response_model=Profile,
    )
    return result.parsed


def profile_to_request(profile: Profile, preferences: str = "") -> str:
    """>>> YOUR PART <<<  Turn a Profile into the plain-language request that
    find_matches (and its ranker) reads.

    Example output:
      "AI software engineering intern with full-stack experience. Level: fresher
       (0.5 years). Looking for: AI Engineer, Backend Developer. Skills: Python,
       FastAPI, SQL. Domains: healthtech. Preferences: remote only, no sales."

    Build it from these parts, joined with spaces:
      1. profile.headline, ending with a full stop
      2. "Level: <experience_level> (<years_experience> years)."
      3. "Looking for: <target_roles joined with ', '>."
      4. "Skills: <first 10 skills joined with ', '>."
      5. "Domains: <domains joined with ', '>."   -> only if there are any domains
      6. "Preferences: <preferences>"             -> only if preferences isn't empty

    Why 10 skills: the ranker reads this for every search; the strongest skills
    matter most and a long list dilutes them.
    """
    # 1. Headline, with exactly one full stop at the end
    headline = profile.headline
    if not headline.endswith("."):
        headline = headline + "."

    parts = [
        headline,
        f"Level: {profile.experience_level} ({profile.years_experience} years).",
        f"Looking for: {', '.join(profile.target_roles)}.",
        f"Skills: {', '.join(profile.skills[:10])}.",
    ]

    # 2. Optional parts: only add them if there's something to say
    if profile.domains:
        parts.append(f"Domains: {', '.join(profile.domains)}.")
    if preferences:
        parts.append(f"Preferences: {preferences}")

    # 3. Join everything with spaces into one paragraph
    return " ".join(parts)