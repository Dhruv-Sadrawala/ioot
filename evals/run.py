"""Evaluate search and ranking against the test requests in evals/cases.json.

Run:   .venv/bin/python -m evals.run              (all cases)
       .venv/bin/python -m evals.run --only ai-engineer-llm
Out:   evals/results.md  (tables)   evals/results.json  (every result, for digging in)

How a case is scored (rules, not human labels, so they're cheap and repeatable):
- relevant:  the job title contains any `good_title` word
- wrong level: the title contains any `avoid_title` word
- never:      title or tags contain a `never` phrase (not the description: postings
              often say "work with our sales team" for non-sales roles). Search results
              aren't expected to avoid these (search doesn't read preferences);
              final recommendations must never contain them.

Limits worth stating in an interview: title rules miss relevant jobs with unusual
titles and can't judge fit quality; the job data changes daily, so numbers move
between runs. They're a regression check and a comparison tool, not ground truth.
"""
import argparse
import json
import re
import statistics
import time
from pathlib import Path

from app import llm
from app.ranking import rank_jobs
from app.search import search
from app.tools import load_jobs

HERE = Path(__file__).parent
SEARCH_K, MATCH_K, CANDIDATES = 10, 5, 20
SEARCH_MODES = ["keyword", "semantic", "hybrid"]
# Groq's free tier allows 8,000 tokens per MINUTE and one ranking is ~7,000, so space
# its calls out. (A real limit of the free fallback: about one search per minute.)
MIN_GAP_SECONDS = {"groq": 55}
_last_call: dict[str, float] = {}


def has_any(text: str, words: list[str]) -> bool:
    """Whole-word, case-insensitive: 'ai' matches 'AI Engineer', not 'Maintenance'."""
    return any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text, re.IGNORECASE) for w in words)


def score_titles(titles: list[str], case: dict) -> dict:
    n = len(titles) or 1
    return {
        "precision": sum(has_any(t, case["good_title"]) for t in titles) / n,
        "wrong_level": sum(has_any(t, case.get("avoid_title", [])) for t in titles) / n,
        "count": len(titles),
    }


def never_hits(job: dict, case: dict) -> bool:
    text = " ".join([job["title"], " ".join(job.get("tags", []))])
    return has_any(text, case.get("never", []))


def rank_with_retry(case: dict, jobs: list[dict], provider: llm.Provider) -> tuple[dict, float]:
    """Free tiers rate-limit and time out. Retry once after a short wait; if it still
    fails, the caller records an error. Errors are a result too: they show how often a
    provider is unavailable, which is why the app fails over to another one."""
    for attempt in range(2):
        gap = MIN_GAP_SECONDS.get(provider.name, 0) - (time.monotonic() - _last_call.get(provider.name, -1e9))
        if gap > 0:
            time.sleep(gap)
        _last_call[provider.name] = start = time.monotonic()
        try:
            out = rank_jobs(case["request"], jobs, k=MATCH_K,
                            complete=lambda m, **k: llm.complete(m, providers=[provider], **k))
            return out, time.monotonic() - start
        except llm.AllProvidersBusy as e:
            provider.cooldown_until = 0  # retrying is our choice here
            last = e
            if attempt == 0:
                print(f"    {provider.name} unavailable ({e}), retrying in 15s")
                time.sleep(15)
    raise last


def run_case(case: dict, providers: list[llm.Provider]) -> dict:
    query = case.get("query") or case["request"]
    row: dict = {"id": case["id"], "search": {}, "ranking": {}}

    for mode in SEARCH_MODES:
        res = search(query, mode=mode, limit=SEARCH_K)
        row["search"][mode] = score_titles([r["title"] for r in res["results"]], case)

    # The ranker reads the same hybrid candidates the app uses.
    ids = [r["id"] for r in search(query, mode="hybrid", limit=CANDIDATES)["results"]]
    found = load_jobs(ids)
    jobs = [found[i] for i in ids if i in found]
    row["candidates_never"] = sum(never_hits(j, case) for j in jobs)

    for p in providers:
        try:
            out, seconds = rank_with_retry(case, jobs, p)
        except Exception as e:
            row["ranking"][p.name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            continue
        matches = out["matches"]
        kept = sum(len(m["reasons"]) for m in matches)
        dropped = out["checks"]["ungrounded_reasons_dropped"]
        row["ranking"][p.name] = {
            **score_titles([m["title"] for m in matches], case),
            "never_violations": sum(never_hits(found[m["job_id"]], case) for m in matches),
            "reasons_kept": kept,
            "reasons_dropped": dropped,
            "unknown_job_ids": out["checks"]["unknown_job_ids"],
            "seconds": round(seconds, 1),
            "titles": [f"{m['fit_score']} {m['title']}" for m in matches],
        }
        time.sleep(3)  # spread calls out for free-tier per-minute limits
    return row


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def summarize(rows: list[dict], providers: list[str]) -> str:
    lines = [f"# ioot eval results\n", f"{len(rows)} test requests. "
             f"Search: top {SEARCH_K}. Ranking: top {MATCH_K} of {CANDIDATES} hybrid candidates.\n"]

    lines += ["## Search: precision@10 (higher is better) and wrong-level rate (lower is better)\n",
              "| mode | precision@10 | wrong level |", "|---|---|---|"]
    for mode in SEARCH_MODES:
        ps = [r["search"][mode]["precision"] for r in rows]
        ws = [r["search"][mode]["wrong_level"] for r in rows]
        lines.append(f"| {mode} | {pct(statistics.mean(ps))} | {pct(statistics.mean(ws))} |")

    lines += ["\n## Ranking: final recommendations\n",
              "| provider | precision@5 | wrong level | never violations | reasons dropped (unverified) | made-up job ids | avg seconds | errors |",
              "|---|---|---|---|---|---|---|---|"]
    for p in providers:
        ok = [r["ranking"][p] for r in rows if "error" not in r["ranking"].get(p, {"error": 1})]
        errors = len(rows) - len(ok)
        if not ok:
            lines.append(f"| {p} | – | – | – | – | – | – | {errors} |")
            continue
        kept = sum(x["reasons_kept"] for x in ok)
        dropped = sum(x["reasons_dropped"] for x in ok)
        lines.append(
            f"| {p} | {pct(statistics.mean(x['precision'] for x in ok))} "
            f"| {pct(statistics.mean(x['wrong_level'] for x in ok))} "
            f"| {sum(x['never_violations'] for x in ok)} "
            f"| {dropped} of {kept + dropped} ({pct(dropped / max(kept + dropped, 1))}) "
            f"| {sum(x['unknown_job_ids'] for x in ok)} "
            f"| {statistics.mean(x['seconds'] for x in ok):.1f} | {errors} |")

    cand_never = sum(r["candidates_never"] for r in rows)
    lines.append(f"\nSearch candidates containing a 'never' phrase: {cand_never} "
                 "(the ranker has to filter these out).\n")

    lines += ["## Per request\n", "| request | " + " | ".join(f"{p} P@5" for p in providers) + " | hybrid P@10 |",
              "|---|" + "---|" * (len(providers) + 1)]
    for r in rows:
        cells = [pct(r["ranking"][p]["precision"]) if "error" not in r["ranking"].get(p, {"error": 1}) else "error"
                 for p in providers]
        lines.append(f"| {r['id']} | " + " | ".join(cells) + f" | {pct(r['search']['hybrid']['precision'])} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="run one case id")
    args = ap.parse_args()

    cases = json.loads((HERE / "cases.json").read_text())
    if args.only:
        cases = [c for c in cases if c["id"] == args.only]
    providers = llm.build_providers()

    rows = []
    for i, case in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {case['id']}")
        rows.append(run_case(case, providers))

    (HERE / "results.json").write_text(json.dumps(rows, indent=2))
    report = summarize(rows, [p.name for p in providers])
    (HERE / "results.md").write_text(report)
    print("\n" + report)


if __name__ == "__main__":
    main()
