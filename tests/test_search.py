"""Pure-function tests for search helpers: no database or API calls."""
from app.ingest.embed import job_text
from app.search import rrf, to_or_query


def test_rrf_rewards_jobs_both_sides_agree_on():
    semantic = ["a", "b", "c"]
    keyword = ["c", "d", "a"]
    ranked = [job_id for job_id, _ in rrf([semantic, keyword])]
    # a: 1/61 + 1/63, c: 1/63 + 1/61 -> tie at the top, both beat single-list jobs.
    assert set(ranked[:2]) == {"a", "c"}
    assert set(ranked[2:]) == {"b", "d"}


def test_rrf_single_list_keeps_order():
    assert [i for i, _ in rrf([["x", "y", "z"]])] == ["x", "y", "z"]


def test_rrf_empty_side_is_ignored():
    assert [i for i, _ in rrf([["x", "y"], []])] == ["x", "y"]


def test_or_query_strips_punctuation_and_joins_with_or():
    assert to_or_query("Python/FastAPI backend, remote!") == "python | fastapi | backend | remote"
    assert to_or_query("!!!") == ""


def test_job_text_puts_title_first_and_truncates_description():
    text = job_text("Backend Engineer", "Acme", "India", ["Developer", ""], "x" * 5000)
    assert text.startswith("Backend Engineer\n")
    assert "Tags: Developer\n" in text
    assert text.count("x") == 3000


def test_search_falls_back_to_keywords_when_embeddings_fail(monkeypatch):
    """Cloudflare down -> keyword results plus a warning, not an error."""
    import app.search as s

    class FakeConn:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql, params):
            return type("R", (), {"fetchall": lambda _self: [
                ("j1", "Python Dev", "Acme", "India", "https://x", "himalayas")]})()

    def broken_semantic(*a, **k):
        raise ConnectionError("cloudflare down")

    monkeypatch.setattr(s, "connect", lambda: FakeConn())
    monkeypatch.setattr(s, "semantic_ids", broken_semantic)
    monkeypatch.setattr(s, "keyword_ids", lambda conn, q, limit: ["j1"])

    out = s.search("python", mode="hybrid")
    assert out["used"] == "keyword"
    assert "ConnectionError" in out["warning"]
    assert [r["id"] for r in out["results"]] == ["j1"]


def test_embed_in_halves_splits_oversized_batches(monkeypatch):
    import httpx
    import numpy as np
    import openai
    import app.ingest.embed as e

    calls = []

    def fake_embed(texts):
        calls.append(len(texts))
        if len(texts) > 2:  # pretend anything over 2 texts is too large
            resp = httpx.Response(400, request=httpx.Request("POST", "https://x"))
            raise openai.BadRequestError("too large", response=resp, body=None)
        return [np.array([float(len(t))]) for t in texts]

    monkeypatch.setattr(e, "embed", fake_embed)
    out = e.embed_in_halves(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [float(v[0]) for v in out] == [1, 2, 3, 4, 5]  # order preserved
    assert calls[0] == 5


def test_partial_fetch_does_not_retire_jobs():
    from app.ingest.run import should_retire
    assert should_retire(1800, 1874)        # normal day-to-day churn
    assert not should_retire(1121, 1874)    # the partial fetch seen in production
    assert should_retire(5, 0)              # first ever import


def test_error_page_is_not_mistaken_for_the_last_page(monkeypatch):
    import httpx, pytest
    from app.ingest import sources
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, json={"error": "slow down"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPStatusError):
        sources.fetch_himalayas(client, max_pages=3)
    assert len(calls) == 4  # retried before giving up
