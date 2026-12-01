"""Failover tests with fake clients: no API keys or network needed.

Run:  .venv/bin/pytest -q
"""
from types import SimpleNamespace

import httpx
import openai
import pytest
from pydantic import BaseModel

from app.llm import AllProvidersBusy, Provider, complete


def status_error(code: int) -> openai.APIStatusError:
    resp = httpx.Response(code, request=httpx.Request("POST", "https://example.test"))
    cls = openai.RateLimitError if code == 429 else openai.APIStatusError
    return cls("fake error", response=resp, body=None)


class FakeClient:
    """Mimics client.chat.completions.create: raises `error`, or replies with `content`."""

    def __init__(self, content: str = "hi", error: Exception | None = None):
        self.calls = 0
        self.error, self.content = error, content
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls += 1
        self.last_kwargs = kwargs
        if self.error:
            raise self.error
        msg = SimpleNamespace(content=self.content, tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def providers(gemini: FakeClient, groq: FakeClient) -> list[Provider]:
    return [Provider("gemini", gemini, "g-model"), Provider("groq", groq, "q-model")]


MSG = [{"role": "user", "content": "hello"}]


def test_uses_gemini_when_it_works():
    gem, groq = FakeClient("from gemini"), FakeClient("from groq")
    r = complete(MSG, providers=providers(gem, groq))
    assert r.provider == "gemini" and r.message.content == "from gemini"
    assert groq.calls == 0


def test_falls_back_to_groq_on_rate_limit_and_cools_gemini_down():
    gem, groq = FakeClient(error=status_error(429)), FakeClient("from groq")
    ps = providers(gem, groq)
    r = complete(MSG, providers=ps)
    assert r.provider == "groq" and r.skipped == ["gemini (RateLimitError)"]
    # Second call skips Gemini entirely while it cools down.
    r2 = complete(MSG, providers=ps)
    assert gem.calls == 1 and r2.skipped == ["gemini (cooling down)"]


def test_bad_request_is_not_hidden_by_failover():
    gem, groq = FakeClient(error=status_error(400)), FakeClient("from groq")
    with pytest.raises(openai.APIStatusError):
        complete(MSG, providers=providers(gem, groq))
    assert groq.calls == 0


def test_all_providers_busy():
    gem, groq = FakeClient(error=status_error(429)), FakeClient(error=status_error(503))
    with pytest.raises(AllProvidersBusy):
        complete(MSG, providers=providers(gem, groq))


def test_structured_output_is_validated():
    class Fit(BaseModel):
        score: int
        reasons: list[str]

    gem = FakeClient('{"score": 82, "reasons": ["Uses FastAPI"]}')
    r = complete(MSG, response_model=Fit, providers=providers(gem, FakeClient()))
    assert r.parsed == Fit(score=82, reasons=["Uses FastAPI"])
    assert gem.last_kwargs["response_format"]["type"] == "json_schema"


def test_tools_and_response_model_together_rejected():
    class X(BaseModel):
        a: int

    with pytest.raises(ValueError):
        complete(MSG, tools=[{"type": "function"}], response_model=X,
                 providers=providers(FakeClient(), FakeClient()))


def test_gemini_thought_signature_kept_for_gemini_stripped_for_groq():
    convo = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"},
         "extra_content": {"google": {"thought_signature": "sig"}}}]}]
    gem, groq = FakeClient("g"), FakeClient("q")
    complete(convo, providers=[Provider("gemini", gem, "g")])
    assert "extra_content" in gem.last_kwargs["messages"][0]["tool_calls"][0]
    complete(convo, providers=[Provider("groq", groq, "q")])
    assert "extra_content" not in groq.last_kwargs["messages"][0]["tool_calls"][0]
    assert "extra_content" in convo[0]["tool_calls"][0]  # caller's copy untouched


def test_bad_structured_output_fails_over_to_next_provider():
    class Fit(BaseModel):
        score: int

    gem = FakeClient("not json at all")
    groq = FakeClient('{"score": 7}')
    r = complete(MSG, response_model=Fit, providers=providers(gem, groq))
    assert r.provider == "groq" and r.parsed == Fit(score=7)
    assert r.skipped == ["gemini (bad structured output)"]


def test_empty_content_fails_over_too():
    class Fit(BaseModel):
        score: int

    gem = FakeClient(None)
    r = complete(MSG, response_model=Fit, providers=providers(gem, FakeClient('{"score": 1}')))
    assert r.provider == "groq"


def test_bad_output_everywhere_is_all_busy():
    class Fit(BaseModel):
        score: int

    with pytest.raises(AllProvidersBusy):
        complete(MSG, response_model=Fit, providers=providers(FakeClient("x"), FakeClient("y")))


def test_rejected_key_fails_over_and_is_logged(capsys):
    gem, groq = FakeClient(error=status_error(401)), FakeClient("from groq")
    r = complete(MSG, providers=providers(gem, groq))
    assert r.provider == "groq"
    assert "CHECK THIS KEY: gemini" in capsys.readouterr().out


def test_bad_keys_everywhere_is_all_busy_not_a_crash():
    gem, groq = FakeClient(error=status_error(503)), FakeClient(error=status_error(401))
    with pytest.raises(AllProvidersBusy):
        complete(MSG, providers=providers(gem, groq))


class FlakyClient(FakeClient):
    """Fails with the given errors first, then replies with `content`."""
    def __init__(self, content, errors):
        super().__init__(content)
        self.errors = list(errors)

    def create(self, **kwargs):
        if self.errors:
            self.calls += 1
            raise self.errors.pop(0)
        return super().create(**kwargs)


def groq_json_error():
    resp = httpx.Response(400, request=httpx.Request("POST", "https://example.test"))
    return openai.BadRequestError("Error code: 400 - Failed to generate JSON. Please adjust your prompt.",
                                  response=resp, body={"error": {"code": "json_validate_failed"}})


def test_groq_json_failure_is_retried_on_same_provider():
    class Fit(BaseModel):
        score: int

    groq = FlakyClient('{"score": 4}', [groq_json_error()])
    r = complete(MSG, response_model=Fit, providers=[Provider("groq", groq, "q")])
    assert r.parsed == Fit(score=4) and groq.calls == 2


def test_groq_json_failure_twice_moves_on():
    class Fit(BaseModel):
        score: int

    gem = FlakyClient("", [groq_json_error(), groq_json_error()])
    groq = FakeClient('{"score": 9}')
    r = complete(MSG, response_model=Fit, providers=providers(gem, groq))
    assert r.provider == "groq" and r.skipped == ["gemini (bad structured output)"]


def test_plain_bad_request_still_raises():
    """A 400 that isn't Groq's JSON check means our request is wrong: don't hide it."""
    with pytest.raises(openai.APIStatusError):
        complete(MSG, providers=providers(FakeClient(error=status_error(400)), FakeClient()))
