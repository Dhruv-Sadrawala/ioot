"""Tests for the agent, using a scripted fake LLM: no API calls.

The first group tests YOUR function, run_one_tool(), directly.
The second group tests the whole loop; it passes once run_one_tool() works.

Run:  .venv/bin/pytest tests/test_agent.py -q
"""
import json
from types import SimpleNamespace

from app.agent import Tool, run_agent, run_one_tool
from app.llm import LLMResult


def text(content: str) -> LLMResult:
    """An LLM reply that is plain text (the loop should stop)."""
    return LLMResult("fake", "fake-model", SimpleNamespace(content=content, tool_calls=None))


def calls(*specs: tuple[str, str, str]) -> LLMResult:
    """An LLM reply that asks for tools: specs are (call_id, tool_name, arguments_json)."""
    tcs = [SimpleNamespace(id=i, type="function", function=SimpleNamespace(name=n, arguments=a))
           for i, n, a in specs]
    return LLMResult("fake", "fake-model", SimpleNamespace(content=None, tool_calls=tcs))


class FakeLLM:
    """Returns the scripted replies in order and remembers what it was sent."""

    def __init__(self, *replies: LLMResult):
        self.replies = list(replies)
        self.sent: list[list[dict]] = []

    def __call__(self, messages, **kwargs):
        self.sent.append([dict(m) for m in messages])
        self.kwargs = kwargs
        return self.replies.pop(0)


def search_tool(log: list) -> Tool:
    def fn(query: str):
        log.append(query)
        return [{"id": "job-1", "title": f"Result for {query}"}]
    return Tool("search_jobs", "Search jobs", {"type": "object",
                "properties": {"query": {"type": "string"}}, "required": ["query"]}, fn)


USER = [{"role": "user", "content": "find python jobs"}]


# ---------- Part 1: run_one_tool() (your function) ----------

def test_one_tool_runs_with_parsed_args():
    log = []
    args, result = run_one_tool("search_jobs", '{"query": "python"}', [search_tool(log)])
    assert args == {"query": "python"}
    assert result == [{"id": "job-1", "title": "Result for python"}]
    assert log == ["python"]


def test_one_tool_unknown_name_returns_error():
    args, result = run_one_tool("delete_everything", "{}", [search_tool([])])
    assert "error" in result


def test_one_tool_bad_json_returns_error():
    args, result = run_one_tool("search_jobs", "{not json", [search_tool([])])
    assert args == {} and "error" in result


def test_one_tool_exception_returns_error_message():
    def boom(query: str):
        raise ValueError("database is down")
    tool = Tool("search_jobs", "Search", {"type": "object"}, boom)
    args, result = run_one_tool("search_jobs", '{"query": "x"}', [tool])
    assert "database is down" in result["error"]


# ---------- Part 2: the whole loop (passes once Part 1 works) ----------


def test_plain_answer_returns_immediately():
    llm = FakeLLM(text("Hello!"))
    out = run_agent(USER, [], complete=llm)
    assert out.reply == "Hello!"
    assert len(llm.sent) == 1
    assert out.providers == ["fake"]


def test_tool_specs_are_sent_to_the_llm():
    llm = FakeLLM(text("ok"))
    run_agent(USER, [search_tool([])], complete=llm)
    assert llm.kwargs["tools"][0]["function"]["name"] == "search_jobs"


def test_runs_tool_then_answers():
    log = []
    llm = FakeLLM(calls(("c1", "search_jobs", '{"query": "python"}')), text("Found 1 job."))
    out = run_agent(USER, [search_tool(log)], complete=llm)

    assert log == ["python"]                      # tool ran with parsed args
    assert out.reply == "Found 1 job."
    second_call = llm.sent[1]
    assert second_call[-2]["role"] == "assistant"  # model sees its own tool call...
    assert second_call[-2]["tool_calls"][0]["id"] == "c1"
    assert second_call[-1] == {                    # ...then the result, linked by id
        "role": "tool", "tool_call_id": "c1",
        "content": json.dumps([{"id": "job-1", "title": "Result for python"}]),
    }
    assert out.tool_calls == [{"name": "search_jobs", "args": {"query": "python"},
                               "result": [{"id": "job-1", "title": "Result for python"}]}]


def test_several_tool_calls_in_one_reply():
    log = []
    llm = FakeLLM(
        calls(("c1", "search_jobs", '{"query": "python"}'),
              ("c2", "search_jobs", '{"query": "fastapi"}')),
        text("done"),
    )
    out = run_agent(USER, [search_tool(log)], complete=llm)
    assert log == ["python", "fastapi"]
    assert [m["tool_call_id"] for m in llm.sent[1] if m["role"] == "tool"] == ["c1", "c2"]
    assert len(out.tool_calls) == 2


def test_unknown_tool_is_reported_back_not_crashed():
    llm = FakeLLM(calls(("c1", "delete_everything", "{}")), text("Sorry, I can't do that."))
    out = run_agent(USER, [search_tool([])], complete=llm)
    tool_msg = llm.sent[1][-1]
    assert tool_msg["role"] == "tool" and "error" in json.loads(tool_msg["content"])
    assert out.reply == "Sorry, I can't do that."


def test_bad_json_arguments_are_reported_back():
    llm = FakeLLM(calls(("c1", "search_jobs", "{not json")), text("retrying failed"))
    run_agent(USER, [search_tool([])], complete=llm)
    assert "error" in json.loads(llm.sent[1][-1]["content"])


def test_tool_exception_is_reported_back():
    def boom(query: str):
        raise ValueError("database is down")
    tool = Tool("search_jobs", "Search", {"type": "object"}, boom)
    llm = FakeLLM(calls(("c1", "search_jobs", '{"query": "x"}')), text("Search is down."))
    out = run_agent(USER, [tool], complete=llm)
    assert "database is down" in json.loads(llm.sent[1][-1]["content"])["error"]
    assert out.reply == "Search is down."


def test_stops_after_max_steps():
    llm = FakeLLM(*[calls((f"c{i}", "search_jobs", '{"query": "x"}')) for i in range(10)])
    out = run_agent(USER, [search_tool([])], complete=llm, max_steps=3)
    assert len(llm.sent) == 3
    assert out.reply  # some apology, not empty


def test_caller_messages_are_not_modified():
    original = [{"role": "user", "content": "hi"}]
    llm = FakeLLM(calls(("c1", "search_jobs", '{"query": "x"}')), text("ok"))
    out = run_agent(original, [search_tool([])], complete=llm)
    assert original == [{"role": "user", "content": "hi"}]
    assert len(out.messages) > 1  # the result has the full conversation
