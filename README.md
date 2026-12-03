# ioot.

**Five jobs that fit you. Not five hundred.**

Upload a resume (or describe yourself in a line). ioot reads today's remote jobs open to
candidates in India, picks the five that fit, and explains why. Every reason quotes the
posting, and every quote is checked against it before you see it.

**Live:** [ioot.dhruvsadrawala.in](https://ioot.dhruvsadrawala.in)

![ioot landing page](docs/landing.png)

## How it works

```mermaid
flowchart LR
    subgraph daily["Every morning (GitHub Actions)"]
        H[Himalayas + Remotive APIs] --> I[Import: clean, upsert,<br/>retire vanished jobs]
        I --> E[Embed new/changed jobs<br/>Cloudflare bge-m3]
        E --> DB[(Neon Postgres<br/>+ pgvector)]
    end
    subgraph request["Each request (FastAPI on Vercel)"]
        R[Resume PDF] --> P[LLM: structured Profile]
        P --> S[Hybrid search<br/>vectors + full-text, RRF]
        DB --> S
        S -->|top 20| K[LLM ranker: score,<br/>reasons with quotes, gaps]
        K --> V[Verify every quote<br/>against the posting]
        V -->|top 5| U[Match cards]
    end
```

1. **Read the resume.** pypdf extracts the text; an LLM turns it into a typed `Profile`
   (level, years, target roles, skills ranked by evidence) using structured output.
   Name and contact details are never part of it.
2. **Search.** Two searches run in Postgres: pgvector cosine search over 1,024-dim bge-m3
   embeddings (meaning) and full-text search with English stemming (exact skills). They're
   merged with Reciprocal Rank Fusion, which uses rank positions only, so the two very
   different score scales never need comparing.
3. **Rank.** An LLM reads the top 20 against the profile and returns JSON: a fit score,
   1-3 reasons that must each quote the posting, and gaps. Stated preferences outrank the
   resume ("role you want", "never show me").
4. **Verify.** Each quote is normalised and looked up in the posting. Reasons whose quote
   isn't there are dropped; jobs left with no verified reason, or with an invented id, are
   not shown. "Never" words are also enforced in code, not just asked of the model.

There is also a terminal agent (`chat.py`): a tool-calling loop where the LLM decides
when to call `find_matches`, `search_jobs` or `get_jobs`, with failures returned to the
model instead of crashing it.

## Evals

17 test requests written like real job seekers (freshers, career switchers, "no sales",
hard cases with few matching jobs), scored with rules: relevant title, wrong seniority,
and "never" violations. Full results in [`evals/results.md`](evals/results.md).

| Search (top 10) | Precision | Wrong level |
|---|---|---|
| Keyword only | 72% | 21% |
| Embeddings only | 63% | 27% |
| **Hybrid (RRF)** | **73%** | 22% |

| Ranking (top 5) | Precision | Wrong level | Never violations | Unverified reasons dropped |
|---|---|---|---|---|
| Gemini | 79% | **5%** | **0** | 1 of 147 |
| Groq | 85%* | 8% | 2 | 1 of 87 |

\* Groq completed 8 of 17 requests under free-tier rate limits.

What the evals showed:
- **The ranker's main value is seniority**: it cut wrong-level jobs from 22% to 5%.
- **Hybrid search is the most consistent**, not always the best: on keyword-heavy
  requests it matches keyword search; it wins on paraphrased ones.
- **They caught a bug unit tests couldn't**: the ranking prompt (~9,200 tokens) exceeded
  Groq's free-tier 8,000 tokens/minute, so every fallback to Groq failed with 413.
  Trimming job text from 1,200 to 700 characters fixed it with no drop in quality.

These are rule-based scores on live data: useful for comparing changes, not a benchmark.

## Reliability

Free-tier providers fail often, so every external call has a fallback:

| If this fails | Then |
|---|---|
| Gemini (timeout, 5xx, rate limit, rejected key) | Same request goes to Groq; Gemini cools down for 60 s |
| A model's JSON misses the schema | One retry on the same provider, then the next provider |
| Every LLM provider | Friendly "busy, try again" (503), never a crash |
| Cloudflare embeddings | Search falls back to keyword-only, with a warning |

Problems found in production and fixed: a Groq key mis-set on Vercel (now logged as
`CHECK THIS KEY` and failed over), Groq rejecting its own JSON with a 400 (now retried),
and Gemini 3's thought signatures, which must be echoed back on tool calls.

## Stack

| | |
|---|---|
| API and pages | FastAPI on Vercel (Singapore, next to the database) |
| Database | Neon Postgres + pgvector (HNSW index) |
| Embeddings | Cloudflare Workers AI, `@cf/baai/bge-m3` |
| LLMs | Gemini (`gemini-3.1-flash-lite`), Groq (`gpt-oss-120b`) as fallback, via one OpenAI-compatible client |
| Daily import | GitHub Actions, 06:00 IST |
| Frontend | Plain HTML/CSS/JS, Geist, light and dark themes |

Embeddings moved from Gemini to Cloudflare after hitting Gemini's free tier of 1,000
embeddings a day, where every search query costs one; Cloudflare's free allowance covers
several full re-embeds a day.

## Run it locally

```bash
docker compose up -d db                 # Postgres + pgvector
python -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env                    # add GEMINI_API_KEY, GROQ_API_KEY, CF_ACCOUNT_ID, CF_API_TOKEN
.venv/bin/python -m app.ingest.run      # fetch jobs
.venv/bin/python -m app.ingest.embed    # embed them
.venv/bin/uvicorn app.main:app --reload # http://localhost:8000
```

```bash
.venv/bin/pytest -q                     # 62 tests, no network needed
.venv/bin/python chat.py                # terminal agent with a step-by-step trace
.venv/bin/python -m evals.run           # evals (uses real LLM quota)
```

## Layout

```
app/
  ingest/      fetch, clean and upsert jobs; embed new ones
  search.py    hybrid search + RRF
  ranking.py   LLM ranker and quote verification
  resume.py    PDF -> structured Profile
  llm.py       Gemini -> Groq failover, structured output, retries
  agent.py     tool-calling loop (used by chat.py)
  main.py      API and pages
evals/         test requests, runner, results
tests/         unit tests with fake LLMs
```

## Known limits

- Remote jobs only, from two sources; Himalayas dominates.
- On free tiers, the Groq fallback handles about one search per minute, and Gemini has
  bad days. When both struggle, searches are slow or return a "try again".
- Evals use title rules, which can't judge fit quality and miss unusual titles.
- Resume text is sent to third-party AI services to be read; ioot itself doesn't store
  it. See [/privacy](https://ioot.dhruvsadrawala.in/privacy).

Jobs data from [Himalayas](https://himalayas.app) and [Remotive](https://remotive.com).

Built by [Dhruv Sadrawala](https://github.com/Dhruv-Sadrawala).
