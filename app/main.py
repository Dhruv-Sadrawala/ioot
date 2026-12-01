"""The web app: a one-page UI at / and a JSON API behind it.

POST /api/match  (form fields)
  resume   optional PDF
  about    optional text, "tell us about yourself"
  role     optional, the role to search for; overrides the resume's roles
  never    optional, comma-separated, e.g. "sales, data entry"

Flow: resume -> Profile (1 LLM call) -> find_matches: hybrid search + ranker (1 LLM call)
      -> drop anything whose title hits a "never" word -> JSON for the page.
"""
import re
import traceback
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.db import connect
from app.embeddings import embed_query
from app.llm import AllProvidersBusy
from app.resume import extract_profile, pdf_to_text, profile_to_request
from app.search import Mode, search
from app.tools import find_matches

app = FastAPI(title="ioot — job matches with reasons")


@app.exception_handler(Exception)
async def unexpected_error(request, exc):
    """Last-resort handler: write the full error to the server log (Vercel's
    Runtime Logs) and give the visitor a clear message, not a bare 500 page."""
    print(f"Unhandled error on {request.method} {request.url.path}:\n"
          + "".join(traceback.format_exception(exc)), flush=True)
    return JSONResponse(status_code=500, content={
        "detail": "Something went wrong on our side. Please try again in a minute."})
STATIC = Path(__file__).parent / "static"
# Vercel rejects request bodies over 4.5 MB before our code runs; stay under it.
MAX_UPLOAD_BYTES = 4 * 1024 * 1024
app.mount("/static", StaticFiles(directory=STATIC), name="static")  # css and fonts


@app.get("/", include_in_schema=False)
def landing():
    return FileResponse(STATIC / "landing.html")


@app.get("/try", include_in_schema=False)
def try_page():
    return FileResponse(STATIC / "try.html")


@app.get("/privacy", include_in_schema=False)
def privacy_page():
    return FileResponse(STATIC / "privacy.html")


# Favicons at the paths browsers ask for. no-cache makes the browser check back each
# time, so it never keeps showing an old or placeholder icon (pages also link them
# with ?v=N, which changes the URL whenever the icon changes).
NO_CACHE = {"Cache-Control": "no-cache, must-revalidate"}
FAVICONS = {
    "favicon.svg": ("favicon.svg", "image/svg+xml"),
    "favicon.ico": ("favicon-32.png", "image/png"),  # browsers accept a PNG here
    "favicon-32.png": ("favicon-32.png", "image/png"),
    "apple-touch-icon.png": ("apple-touch-icon.png", "image/png"),
}


def _favicon_route(file: str, media_type: str):
    def serve():
        return FileResponse(STATIC / file, media_type=media_type, headers=NO_CACHE)
    return serve


# One explicit route per icon: a catch-all "/{name}" would swallow /health.
for _path, (_file, _type) in FAVICONS.items():
    app.add_api_route(f"/{_path}", _favicon_route(_file, _type), methods=["GET"], include_in_schema=False)


@app.get("/health")
def health(check_embeddings: bool = False):
    """?check_embeddings=true also makes one tiny embedding call and reports the
    provider's own error message (never our settings) if it fails."""
    embeddings = None
    if check_embeddings:
        try:
            embed_query("health check")
            embeddings = "ok"
        except Exception as e:
            body = getattr(e, "body", None)
            embeddings = {"error": type(e).__name__, "provider_says": body if isinstance(body, (dict, list, str)) else str(e)[:300]}
    with connect() as conn:
        total, active, embedded = conn.execute(
            """SELECT count(*), count(*) FILTER (WHERE active),
                      count(*) FILTER (WHERE active AND embedding IS NOT NULL) FROM jobs"""
        ).fetchone()
    # Shape checks only, never the values: catches swapped, padded or missing settings.
    acct, token = settings.cf_account_id, settings.cf_api_token
    config = {
        "cf_account_id_ok": bool(re.fullmatch(r"[0-9a-f]{32}", acct)),
        "cf_api_token_ok": 30 <= len(token) <= 80 and token == token.strip(),
        "gemini_key_set": bool(settings.gemini_api_key),
        "groq_key_set": bool(settings.groq_api_key),
    }
    out = {"ok": True, "jobs": total, "active_jobs": active, "embedded_jobs": embedded, "config": config}
    if embeddings is not None:
        out["embeddings"] = embeddings
    return out


@app.get("/jobs/search")
def search_jobs(q: str, mode: Mode = "hybrid", limit: int = Query(10, ge=1, le=50)):
    """Hybrid by default; mode=semantic or mode=keyword for comparison."""
    return search(q, mode=mode, limit=limit)


def parse_never(never: str) -> list[str]:
    return [w.strip().lower() for w in never.split(",") if w.strip()]


def breaks_never(title: str, words: list[str]) -> bool:
    """Whole-word match, so 'sales' blocks 'Sales Executive' but 'it' wouldn't block 'Kit'."""
    return any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", title, re.IGNORECASE) for w in words)


def read_resume(resume: UploadFile) -> bytes:
    data = resume.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "That file is over 4 MB. Please upload a smaller PDF.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "Please upload a PDF.")
    return data


@app.post("/api/match")
def match(
    resume: UploadFile | None = File(None),
    about: str = Form(""),
    role: str = Form(""),
    never: str = Form(""),
):
    about, role = about.strip()[:2000], role.strip()[:200]
    never_words = parse_never(never[:300])

    try:
        profile = None
        if resume is not None and resume.filename:
            profile = extract_profile(pdf_to_text(read_resume(resume)))
        if profile is None and not about and not role:
            raise HTTPException(400, "Upload a resume, or tell us a little about yourself.")

        # What the ranker reads: background first, then what they asked for.
        parts = [profile_to_request(profile)] if profile else []
        if about:
            parts.append(about)
        if role:
            parts.append(f"Wants {role} roles only.")
        if never_words:
            parts.append(f"Never show: {', '.join(never_words)}.")
        request_text = " ".join(parts)

        # What search looks for: the role they asked for beats the resume's roles.
        if role:
            query = role
        elif profile:
            query = " ".join(profile.target_roles[:2] + profile.skills[:3])
        else:
            query = about

        result = find_matches(request_text, query=query)
    except AllProvidersBusy:
        raise HTTPException(503, "Our AI providers are busy or out of free quota. "
                                 "Please try again in a few minutes.")
    except ValueError as e:  # unreadable PDF
        raise HTTPException(400, str(e))

    # Enforced in code, not just asked of the LLM: "never" means never.
    matches = result.get("matches", [])
    kept = [m for m in matches if not breaks_never(m["title"], never_words)]
    return {
        "profile": profile.model_dump() if profile else None,
        # The role the visitor asked for, when it overrode the resume's roles; the
        # page shows it so the profile card doesn't contradict the request.
        "searching_for": role or None,
        "matches": kept,
        "removed_by_never": len(matches) - len(kept),
        "checks": result.get("checks", {}),
        "warning": result.get("warning") or result.get("note"),
        "provider": result.get("provider"),
    }
