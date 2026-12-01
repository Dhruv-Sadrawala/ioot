"""One LLM interface, two providers: Gemini first, Groq when Gemini is busy.

Both expose OpenAI-compatible chat APIs, so a single SDK talks to both.

Only chat calls fail over. Embeddings always come from Gemini: vectors from two
different models live in different spaces, so mixing them would silently break search.

Every result records which provider answered, so evals can report it.

Check your keys and models:  python -m app.llm
"""
import time
from dataclasses import dataclass, field

import openai
from pydantic import BaseModel, ValidationError

from app.config import settings

# After a provider is rate-limited, skip it for this long instead of hitting it again.
COOLDOWN_SECONDS = 60
# Errors that mean "try the other provider", not "your request is wrong".
FAILOVER_STATUS = {429, 500, 502, 503, 504}
# A rejected key (401/403) on one provider shouldn't take the site down while the
# other provider works, but it's a configuration mistake, so it's logged loudly.
BAD_KEY_STATUS = {401, 403}


@dataclass
class Provider:
    name: str
    client: openai.OpenAI
    model: str
    cooldown_until: float = 0.0


@dataclass
class LLMResult:
    provider: str
    model: str
    message: object                       # the assistant message (text and/or tool calls)
    parsed: BaseModel | None = None       # set when response_model was given
    skipped: list[str] = field(default_factory=list)  # providers tried before this one


class AllProvidersBusy(RuntimeError):
    pass


def build_providers() -> list[Provider]:
    providers = []
    if settings.gemini_api_key:
        providers.append(Provider(
            "gemini",
            # No SDK retries: on a 429 we move to Groq at once instead of waiting.
            # Short timeout: it normally answers in 1-8 s; slower means it's struggling,
            # and failing over beats making the visitor wait.
            openai.OpenAI(api_key=settings.gemini_api_key, base_url=settings.gemini_base_url,
                          max_retries=0, timeout=12),
            settings.chat_model,
        ))
    if settings.groq_api_key:
        providers.append(Provider(
            "groq",
            # Last resort, so let the SDK retry with backoff.
            openai.OpenAI(api_key=settings.groq_api_key, base_url=settings.groq_base_url,
                          max_retries=2, timeout=60),
            settings.groq_model,
        ))
    if not providers:
        raise RuntimeError("Set GEMINI_API_KEY and/or GROQ_API_KEY in .env")
    return providers


_providers: list[Provider] | None = None


def _get_providers() -> list[Provider]:
    global _providers
    if _providers is None:
        _providers = build_providers()
    return _providers


def _should_fail_over(e: Exception) -> bool:
    if isinstance(e, (openai.APITimeoutError, openai.APIConnectionError)):
        return True
    return isinstance(e, openai.APIStatusError) and e.status_code in FAILOVER_STATUS | BAD_KEY_STATUS


def _is_bad_json_error(e: Exception) -> bool:
    """Groq rejects its own reply with 400 "Failed to generate JSON" when it misses
    our schema. That's a 'try again', not a bad request on our side."""
    if not isinstance(e, openai.BadRequestError):
        return False
    text = f"{e} {getattr(e, 'body', '')}"
    return "json_validate_failed" in text or "Failed to generate JSON" in text


def strip_provider_extras(messages: list[dict]) -> list[dict]:
    """Remove Gemini-only fields (thought signatures on tool calls) before sending
    a conversation to another provider, which may reject unknown fields."""
    out = []
    for m in messages:
        if m.get("tool_calls"):
            m = {**m, "tool_calls": [{k: v for k, v in tc.items() if k != "extra_content"}
                                     for tc in m["tool_calls"]]}
        out.append(m)
    return out


def complete(
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    response_model: type[BaseModel] | None = None,
    temperature: float = 0.2,
    providers: list[Provider] | None = None,
) -> LLMResult:
    """Send a chat request, failing over Gemini -> Groq on rate limits and outages.

    tools:          OpenAI-format tool definitions; the reply may contain tool_calls.
    response_model: a Pydantic model; the reply is forced to JSON and validated into it.
    Use one or the other in a single call, not both.
    """
    if tools and response_model:
        raise ValueError("Use tools or response_model in one call, not both")

    kwargs: dict = {"messages": messages, "temperature": temperature}
    if tools:
        kwargs["tools"] = tools
    if response_model:
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": response_model.__name__,
                            "schema": response_model.model_json_schema()},
        }

    skipped: list[str] = []
    last_error: Exception | None = None
    # Structured output gets one retry on the same provider: models (and Groq's
    # server-side JSON check) sometimes miss the schema at random, and a second
    # try usually works. Outages and rejected keys move straight to the next one.
    attempts = 2 if response_model else 1
    for p in providers if providers is not None else _get_providers():
        if time.monotonic() < p.cooldown_until:
            skipped.append(f"{p.name} (cooling down)")
            continue
        msgs = messages if p.name == "gemini" else strip_provider_extras(messages)
        for attempt in range(attempts):
            last_try = attempt + 1 == attempts
            try:
                resp = p.client.chat.completions.create(model=p.model, **{**kwargs, "messages": msgs})
            except Exception as e:
                last_error = e
                if _is_bad_json_error(e):
                    if not last_try:
                        continue
                    skipped.append(f"{p.name} (bad structured output)")
                    break
                if not _should_fail_over(e):
                    raise
                if getattr(e, "status_code", None) in BAD_KEY_STATUS:
                    print(f"CHECK THIS KEY: {p.name} rejected our API key ({e.status_code}); "
                          f"trying the next provider.", flush=True)
                p.cooldown_until = time.monotonic() + COOLDOWN_SECONDS
                skipped.append(f"{p.name} ({type(e).__name__})")
                break

            message = resp.choices[0].message if resp.choices else None
            if message is None:
                skipped.append(f"{p.name} (empty reply)")
                break
            parsed = None
            if response_model:
                try:
                    parsed = response_model.model_validate_json(message.content or "")
                except ValidationError as e:
                    last_error = e
                    if not last_try:
                        continue
                    skipped.append(f"{p.name} (bad structured output)")
                    break
            return LLMResult(p.name, p.model, message, parsed, skipped)

    raise AllProvidersBusy(f"No provider available: {', '.join(skipped)}") from last_error


if __name__ == "__main__":
    class Ping(BaseModel):
        ok: bool
        says: str

    for p in build_providers():
        try:
            r = complete(
                [{"role": "user", "content": "Reply with ok=true and says='hello'."}],
                response_model=Ping, providers=[p],
            )
            print(f"{p.name:7} {p.model:28} OK   {r.parsed}")
        except Exception as e:
            print(f"{p.name:7} {p.model:28} FAIL {type(e).__name__}: {str(e)[:200]}")
