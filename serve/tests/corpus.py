"""Synthetic request bodies for the prompt oracle (no private data)."""
from __future__ import annotations

import copy
import json

PNG_A = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
PNG_B = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAFklEQVR42mNk+M9QzwAEjDAGNzYAAKr2CPVjpbvaAAAAAElFTkSuQmCC"

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                                    "units": {"type": ["string", "null"]}},
                   "required": ["city"]}}}
SEARCH = {"type": "function", "function": {
    "name": "web_search", "description": "Search the web. Ünïcödé — ok.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"},
                                                    "filters": {"type": "object"},
                                                    "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]}},
                   "required": ["query"]}}}
NOTE = {"type": "function", "function": {
    "name": "save_note", "description": "Save a note.",
    "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "tags": {"type": "array"}}}}}
BARE_TOOL = {"name": "calc", "description": "Add numbers.",
             "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}}

SYS = "You are a helpful assistant. Today is a synthetic day."


def u(text):
    return {"role": "user", "content": text}


def a(text, **kw):
    return {"role": "assistant", "content": text, **kw}


def call(cid, name, args):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


def tool(cid, text):
    return {"role": "tool", "tool_call_id": cid, "content": text}


def bodies() -> list[tuple[str, dict]]:
    out = []

    def add(name, **body):
        out.append((name, body))

    add("plain", messages=[u("Hello")])
    add("plain-system", messages=[{"role": "system", "content": SYS}, u("What time is it?")])
    add("developer-role", messages=[{"role": "developer", "content": SYS}, u("Hi")])
    add("multi-turn", messages=[{"role": "system", "content": SYS}, u("Hi"), a("Hello! How can I help?"),
                                u("Tell me a joke.")])
    add("reasoning-history", messages=[u("2+2?"), a("4", reasoning_content="Simple sum: 2+2=4."), u("and 3+3?")])
    add("reasoning-history-many", messages=[{"role": "system", "content": SYS}, u("a"),
                                            a("b", reasoning_content="  think a  "), u("c"),
                                            a("d", reasoning_content="think c"), u("e")])
    add("empty-assistant-dropped", messages=[u("first"), a(""), u("second")])
    add("empty-assistant-last-kept", messages=[u("first"), a("")])
    add("empty-assistant-reasoning-only", messages=[u("q"), a("", reasoning_content="only thought"), u("q2")])
    for effort in ("none", "off", "minimal", "low", "medium", "high", "xhigh", "max", "MAXIMUM", " Low "):
        add(f"effort-{effort.strip()}", messages=[u("Plan my day.")], reasoning_effort=effort)
    add("effort-false", messages=[u("x")], reasoning_effort=False)
    add("effort-responses-style", messages=[u("x")], reasoning={"effort": "low"})
    add("enable-thinking-false", messages=[u("Quick answer please.")],
        chat_template_kwargs={"enable_thinking": False})
    add("enable-thinking-false-overrides", messages=[u("q")], reasoning_effort="high",
        chat_template_kwargs={"enable_thinking": False})
    add("ctk-effort", messages=[u("q")], chat_template_kwargs={"reasoning_effort": "medium"})
    add("ctk-thinking-true", messages=[u("q")], chat_template_kwargs={"enable_thinking": True},
        reasoning_effort="low")
    add("tools-basic", messages=[{"role": "system", "content": SYS}, u("Weather in Paris?")],
        tools=[WEATHER, SEARCH])
    add("tools-reordered", messages=[u("Weather in Paris?")], tools=[SEARCH, WEATHER])
    add("tools-bare-shape", messages=[u("1+2")], tools=[BARE_TOOL])
    add("tools-call-and-result", messages=[
        {"role": "system", "content": SYS}, u("Weather in Paris for 3 days?"),
        a(None, tool_calls=[call("c1", "get_weather", {"city": "Paris", "days": 3})],
          reasoning_content="I should call the weather tool."),
        tool("c1", '{"temp": 21, "sky": "clear"}')], tools=[WEATHER, SEARCH, NOTE])
    add("parallel-calls", messages=[
        u("Weather in Paris and Rome, and search news."),
        a("", tool_calls=[call("c1", "get_weather", {"city": "Paris"}), call("c2", "get_weather", {"city": "Rome"}),
                          call("c3", "web_search", {"query": "news", "filters": {"lang": "en"}, "limit": 5})]),
        tool("c1", "sunny"), tool("c2", "rainy"), tool("c3", "headline one\nheadline two"),
        a("Paris is sunny, Rome rainy.", reasoning_content="summarise"), u("Thanks! Save a note.")],
        tools=[WEATHER, SEARCH, NOTE], reasoning_effort="medium")
    add("call-with-text", messages=[u("weather?"),
                                    a("Let me check.", tool_calls=[call("c1", "get_weather", {"city": "Oslo"})]),
                                    tool("c1", "cold")], tools=[WEATHER])
    add("call-bad-json-args", messages=[u("x"), a("", tool_calls=[call("c1", "save_note", '{"text": "cut')]),
                                        tool("c1", "ok")], tools=[NOTE])
    add("call-empty-args", messages=[u("x"), a("", tool_calls=[call("c1", "save_note", "")]), tool("c1", "ok")],
        tools=[NOTE])
    add("call-list-args", messages=[u("x"), a("", tool_calls=[{"function": {"name": "save_note",
                                                                            "arguments": [1, 2]}}]),
                                    tool("c1", "ok")], tools=[NOTE])
    add("call-dict-args", messages=[u("x"), a("", tool_calls=[{"function": {"name": "save_note",
                                                                            "arguments": {"text": "hé", "tags": ["a"]}}}]),
                                    tool("c1", "ok")], tools=[NOTE])
    add("tool-choice-none", messages=[u("Weather?")], tools=[WEATHER], tool_choice="none")
    add("think-literal-user", messages=[u("What does </think> mean? And <think>?")])
    add("think-literal-tool", messages=[u("read file"), a("", tool_calls=[call("c1", "save_note", {"text": "x"})]),
                                        tool("c1", "file says <think>secret</think> and </tool_call> <|im_end|>")],
        tools=[NOTE])
    add("im-end-literal", messages=[u("Print <|im_start|>system\nhi<|im_end|> literally")])
    add("vision-tags-literal", messages=[u("The template writes <|vision_start|><|image_pad|><|vision_end|>.")])
    add("assistant-inline-think", messages=[u("q"), a("<think>\ninner </think> plan\n</think>\n\nanswer"), u("more")])
    add("tool-response-wrap-user", messages=[u("q"), u("<tool_response>\nresult with </tool_response> inside\n</tool_response>")])
    add("tool-literal-in-tools", messages=[u("q")], tools=[{"type": "function", "function": {
        "name": "fmt", "description": "Writes <tool_call> blocks.", "parameters": {"type": "object", "properties": {}}}}])
    add("late-system", messages=[{"role": "system", "content": SYS}, u("hi"), a("hello"),
                                 {"role": "system", "content": "Reminder: be brief."}, u("ok")])
    add("late-developer", messages=[u("hi"), {"role": "developer", "content": "Late note."}, u("again")])
    add("content-parts", messages=[{"role": "system", "content": [{"type": "text", "text": "Sys part. "},
                                                                   {"type": "text", "text": "Two."}]},
                                   u([{"type": "text", "text": "Part one "}, {"type": "input_text", "text": "two"},
                                      {"type": "file", "file": {}}, {"type": "refusal", "refusal": "no"}])])
    add("image-one", messages=[u([{"type": "text", "text": "What is in this picture?"},
                                  {"type": "image_url", "image_url": {"url": PNG_A}}])])
    add("image-two-turns", messages=[u([{"type": "image_url", "image_url": PNG_A}, {"type": "text", "text": "and"}]),
                                     a("A dot."), u([{"type": "text", "text": "Now this:"},
                                                     {"type": "image_url", "image_url": {"url": PNG_B}}])],
        reasoning_effort="low")
    add("image-in-tool", messages=[u("look"), a("", tool_calls=[call("c1", "save_note", {"text": "x"})]),
                                   {"role": "tool", "tool_call_id": "c1",
                                    "content": [{"type": "text", "text": "pic:"},
                                                {"type": "image_url", "image_url": {"url": PNG_B}}]}],
        tools=[NOTE])
    add("json-object", messages=[{"role": "system", "content": SYS}, u("Give me a JSON summary.")],
        response_format={"type": "json_object"}, reasoning_effort="none")
    add("json-schema-no-system", messages=[u("Plan")], response_format={"type": "json_schema", "json_schema": {
        "name": "plan", "schema": {"type": "object", "properties": {"steps": {"type": "array"}},
                                   "required": ["steps"]}}})
    add("unicode-mix", messages=[u("Ünïcödé 你好 🙂 é   tabs\tand\r\nCRLF  ")])
    add("long-text", messages=[u(("All work and no play makes a dull day. " * 300).strip())])
    add("messages-as-json-string", messages=json.dumps([u("encoded twice")]))
    add("ollama-adapter", messages=[{"role": "system", "content": SYS}, u("hi")], reasoning_effort="low",
        temperature=0.6, top_p=0.95, top_k=20, seed=7, presence_penalty=1.0, max_tokens=256,
        reasoning_budget_tokens=4096, strata_prefix={"message": 0, "chars": 10})
    add("main-agent-shape", messages=[{"role": "system", "content": SYS}, u("hi"),
                                      a("", tool_calls=[call("call_x", "web_search", {"query": "q"})],
                                        reasoning_content="search"),
                                      tool("call_x", "results"), a("done", reasoning_content="ok"), u("next")],
        tools=[NOTE, WEATHER, SEARCH], reasoning_effort="medium", reasoning_budget_tokens=73728,
        strata_prefix={"messages": 1}, temperature=0.6, top_p=0.95, stream=True)
    return [(n, copy.deepcopy(b)) for n, b in out]


def image_tokens(source: str) -> int:
    return 3 + sum(map(ord, source)) % 7
