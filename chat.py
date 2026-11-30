"""Chat with the agent in your terminal and watch every step it takes.

Run:   .venv/bin/python chat.py
Quit:  type 'exit' (or press Ctrl+C)

Needs Postgres running (docker compose up -d db) and the keys in .env.
"""
import json

from app.agent import run_agent
from app.tools import ALL_TOOLS

SYSTEM_PROMPT = """You are ioot, a job-matching assistant for students and early-career \
people in India. You find real remote jobs that fit what the person wants.

How you work:
- For recommendations, call find_matches with everything you know about what the \
person wants: role, skills, level, and what they won't take.
- Present at most 5 matches. For each: title, company, fit score, apply link, the \
reasons with their quoted evidence, and any gaps. Use only reasons that find_matches \
returned; never add your own.
- Never invent jobs, companies or links. search_jobs and get_jobs are there if the \
person asks about a specific job or wants to browse.
- If the request is too vague to search (no role or skill at all), ask one short question first.
"""

GREY, BLUE, GREEN, YELLOW, RESET = "\033[90m", "\033[94m", "\033[92m", "\033[93m", "\033[0m"


def show_step(kind: str, data: dict) -> None:
    """Print each step of the agent loop as it happens."""
    if kind == "llm":
        skipped = f" (skipped: {', '.join(data['skipped'])})" if data["skipped"] else ""
        print(f"{GREY}  · asked the LLM, answered by {data['provider']}{skipped}{RESET}")
    elif kind == "tool_call":
        print(f"{BLUE}  → LLM wants to call {data['name']}({data['arguments']}){RESET}")
    elif kind == "tool_result":
        result = data["result"]
        if isinstance(result, dict) and "error" in result:
            summary = f"{YELLOW}error: {result['error']}"
        elif isinstance(result, dict) and "matches" in result:
            checks = result.get("checks", {})
            summary = (f"{len(result['matches'])} matches: "
                       + "; ".join(f"{m['title'][:30]} ({m['fit_score']})" for m in result["matches"])
                       + f"  [dropped: {checks.get('ungrounded_reasons_dropped', 0)} unverified reasons, "
                       f"{checks.get('unknown_job_ids', 0)} made-up jobs]")
        elif isinstance(result, dict) and "jobs" in result:
            summary = f"{len(result['jobs'])} jobs: " + "; ".join(j["title"][:40] for j in result["jobs"][:3])
        else:
            summary = json.dumps(result, default=str)[:120]
        print(f"{BLUE}  ← {data['name']} returned {summary}{RESET}")


def main() -> None:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print(f"{GREEN}ioot: Hi! What kind of job are you looking for?{RESET}  (type 'exit' to quit)")
    while True:
        try:
            user = input("\nyou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user.lower() in {"exit", "quit"}:
            break
        if not user:
            continue
        messages.append({"role": "user", "content": user})
        result = run_agent(messages, ALL_TOOLS, on_event=show_step)
        # Keep the whole conversation, tool turns included, so the next turn has context.
        messages = result.messages
        print(f"\n{GREEN}ioot:{RESET} {result.reply}")


if __name__ == "__main__":
    main()
