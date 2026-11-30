"""The agent loop: the model decides which tool to call, our code runs it,
the result goes back to the model, repeat until it answers in plain text.

    messages ──► LLM ──► text?  ──► done
                  ▲        │
                  │   tool calls
                  │        ▼
                  └── run each tool, append its result

Run the tests:  .venv/bin/pytest tests/test_agent.py -q
"""
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from app import llm

MAX_STEPS = 8  # LLM calls per user turn; stops a confused model looping forever


@dataclass
class Tool:
    name: str
    description: str          # the model reads this to decide when to call the tool
    parameters: dict          # JSON Schema for the arguments
    fn: Callable[..., Any]    # called as fn(**arguments); must return something JSON-serialisable

    def spec(self) -> dict:
        """The tool in the OpenAI format both Gemini and Groq accept."""
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description,
                         "parameters": self.parameters},
        }


@dataclass
class AgentResult:
    reply: str                                             # final text for the user
    messages: list[dict]                                   # full conversation, including tool turns
    tool_calls: list[dict] = field(default_factory=list)   # [{"name", "args", "result"}] for evals and debugging
    providers: list[str] = field(default_factory=list)     # which provider answered each LLM call


def assistant_to_dict(message) -> dict:
    """Turn the SDK's assistant message into the dict we send back next turn.
    The model needs to see its own tool calls, with their ids, before the tool results."""
    d: dict = {"role": "assistant", "content": message.content or ""}
    if message.tool_calls:
        d["tool_calls"] = []
        for tc in message.tool_calls:
            call = {"id": tc.id, "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            # Gemini 3 attaches a "thought signature" to each tool call and rejects the
            # next request (400) unless it comes back unchanged. llm.complete() strips
            # it again for providers that don't use it.
            extra = getattr(tc, "extra_content", None)
            if extra:
                call["extra_content"] = extra
            d["tool_calls"].append(call)
    return d


def tool_result_message(tool_call_id: str, result: Any) -> dict:
    """A tool's output, linked to the call that asked for it by tool_call_id."""
    return {"role": "tool", "tool_call_id": tool_call_id,
            "content": json.dumps(result, default=str)}


def run_one_tool(name: str, arguments: str, tools: list[Tool]) -> tuple[dict, Any]:
    """>>> YOUR PART <<<  Run ONE tool the model asked for, and never crash.

    name:       the tool the model wants, e.g. "search_jobs"
    arguments:  a JSON *string* from the model, e.g. '{"query": "python"}'
    tools:      the tools we offered it

    Return (args, result):
      args    the parsed arguments as a dict ({} if they couldn't be parsed)
      result  whatever the tool returned, OR {"error": "<what went wrong>"}

    Three things can go wrong. For each, return an {"error": ...} result instead
    of raising, so the model can read the problem and try something else:
      1. `arguments` isn't valid JSON          -> json.loads raises
      2. no tool in `tools` has this name       -> the model made one up
      3. the tool itself raises (e.g. DB down)  -> use str(e) in the error

    Check:  .venv/bin/pytest tests/test_agent.py -q
    """
        # 1. Read the note: text → dict
    try:
        args = json.loads(arguments)
    except json.JSONDecodeError:
        return {}, {"error": f"Arguments were not valid JSON: {arguments}"}

    # 2. Find the tool with that name
    tool = None
    for t in tools:
        if t.name == name:
            tool = t
    if tool is None:
        return args, {"error": f"There is no tool called {name}"}

    # 3. Use it
    try:
        result = tool.fn(**args)
    except Exception as e:
        return args, {"error": str(e)}

    return args, result


def run_agent(
    messages: list[dict],
    tools: list[Tool],
    complete: Callable[..., llm.LLMResult] = llm.complete,
    max_steps: int = MAX_STEPS,
    on_event: Callable[[str, dict], None] | None = None,
) -> AgentResult:
    """Run the loop until the model replies with text, or max_steps LLM calls are used.

    complete:  the LLM call; tests pass a fake one here.
    on_event:  optional callback so chat.py can print each step as it happens.
    """
    emit = on_event or (lambda kind, data: None)
    msgs = list(messages)            # copy: never change the caller's list
    providers: list[str] = []
    tool_log: list[dict] = []

    for _ in range(max_steps):
        # 1. Ask the model, showing it every tool it may use.
        result = complete(msgs, tools=[t.spec() for t in tools])
        providers.append(result.provider)
        message = result.message
        emit("llm", {"provider": result.provider, "skipped": result.skipped})

        # 2. Plain text means the model is done: that's the answer.
        if not message.tool_calls:
            return AgentResult(message.content or "", msgs + [assistant_to_dict(message)],
                               tool_log, providers)

        # 3. Otherwise it wants tools. Record its request in the conversation first:
        #    the API needs the model's tool call to appear before the tool's result.
        msgs.append(assistant_to_dict(message))

        # 4. Run each requested tool and append its result, linked by the call's id.
        for tc in message.tool_calls:
            emit("tool_call", {"name": tc.function.name, "arguments": tc.function.arguments})
            args, output = run_one_tool(tc.function.name, tc.function.arguments, tools)
            emit("tool_result", {"name": tc.function.name, "result": output})
            msgs.append(tool_result_message(tc.id, output))
            tool_log.append({"name": tc.function.name, "args": args, "result": output})

        # 5. Loop: the model now sees the tool results and decides what to do next.

    # 6. Out of steps: the model kept calling tools without answering.
    return AgentResult("Sorry, I couldn't finish that. Could you rephrase or narrow it down?",
                       msgs, tool_log, providers)
