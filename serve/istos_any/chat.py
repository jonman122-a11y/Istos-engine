"""Messages to a prompt by the model's own template, and its reply back into thoughts, words and tool calls."""

from __future__ import annotations

import json
import re
import time
import uuid

from istos_serve import structured
from istos_serve.output import StreamParser, parse_call
from istos_serve.prompt import ChatTemplate, literal_marks, mark_literals, text_of, unmark

from .words import QUOTED

STOPS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "<end_of_turn>", "<|user|>", "<|observation|>", "</s>",
         "<|END_OF_TURN_TOKEN|>", "<|end|>", "<|eom_id|>", "<|return|>", "<|call|>")
OPENERS = ("<tool_call>", "[TOOL_CALLS]", "<function=", "```tool_code", "```tool_call")
# A tag that transformers adds to templates to mark what the model wrote. It changes no text.
_GENERATION = re.compile(r"\{%(-?)\s*(end)?generation\s*(-?)%\}")
FALLBACK = """

You can use tools. To use one, reply with only this, and nothing after it:
<tool_call>
{"name": "TOOL", "arguments": {"PARAMETER": VALUE}}
</tool_call>
The result comes back as a message that starts with "Tool result". The tools, as JSON schemas:
"""


class _Text(ChatTemplate):
    """The template engine of Istos serve, for a template that is held in the model file."""

    def __init__(self, text: str):
        class Held:
            def __init__(self, *_):
                pass

            def read_text(self, **_):
                return text

        import istos_serve.prompt as prompt

        real, prompt.Path = prompt.Path, Held
        try:
            super().__init__("")
        finally:
            prompt.Path = real
        self.template.globals["strftime_now"] = time.strftime


class Chat:
    def __init__(self, meta: dict, words):
        text = meta.get("tokenizer.chat_template")
        if not text:
            raise ValueError("the file has no chat template")
        self.words = words
        self.template = _Text(_GENERATION.sub(lambda m: f"{{%{m[1]} {'endif' if m[2] else 'if true'} {m[3]}%}}", text))
        self.qwen4 = words.pre == "qwen4"
        self._marks = literal_marks(words.controls) if self.qwen4 else None
        self.has_tools = "tools" in text
        self.takes_system = "system" in text
        piece = lambda i: words.pieces[i] if i is not None else ""
        self.names = {"bos_token": piece(words.bos), "eos_token": piece(words.eos)}
        ends = {words.special[s] for s in STOPS if s in words.special}
        ends |= {meta[key] for key in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id") if key in meta}
        self.stops = sorted(ends)
        names = sorted((n for n in words.controls if len(n) > 1), key=len, reverse=True)
        self._names = re.compile("|".join(map(re.escape, names))) if names else None

    def _quoted(self, text):
        """What a person or a tool wrote cannot open or close a turn: names of control tokens in it are only words."""
        return self._names.sub(lambda m: m[0][0] + QUOTED + m[0][1:], text) if self._names else text

    # ---------------------------------------------------------------- in
    def _messages(self, messages, tools):
        out = []
        for m in messages:
            m = {**m, "content": text_of(m.get("content"))}
            if m["role"] != "assistant":
                m["content"] = self._quoted(m["content"])
            if m["role"] == "developer":
                m["role"] = "system"
            calls = []
            for call in m.get("tool_calls") or ():
                function = call.get("function") or {}
                arguments = function.get("arguments") or {}
                if isinstance(arguments, str):
                    arguments = json.loads(arguments or "{}")
                calls.append({"id": call.get("id") or "", "type": "function", "function": {"name": function.get("name"), "arguments": arguments}})
            if calls:
                m["tool_calls"] = calls
            if not self.has_tools:   # The template knows nothing of tools, so they are explained in words.
                if m["role"] == "tool":
                    m = {"role": "user", "content": "Tool result: " + m["content"]}
                elif calls:
                    m = {"role": "assistant", "content": (m["content"] + "\n" + "\n".join(
                        "<tool_call>\n" + json.dumps(call["function"], ensure_ascii=False) + "\n</tool_call>" for call in calls)).strip()}
            out.append(m)
        if tools and not self.has_tools:
            words = FALLBACK + "\n".join(json.dumps(tool.get("function", tool), ensure_ascii=False) for tool in tools)
            if out and out[0]["role"] == "system":
                out[0] = {**out[0], "content": out[0]["content"] + words}
            else:
                out.insert(0, {"role": "system", "content": words.strip()})
        if not self.takes_system and out and out[0]["role"] == "system":
            first = out.pop(0)["content"]
            out[0] = {**out[0], "content": first + "\n\n" + out[0]["content"]} if out else {"role": "user", "content": first}
        # Some templates insist that user and assistant take turns.
        joined = []
        for m in out:
            if joined and not self.has_tools and m["role"] == joined[-1]["role"] and m["role"] in ("user", "assistant"):
                joined[-1] = {**joined[-1], "content": joined[-1]["content"] + "\n\n" + m["content"]}
            else:
                joined.append(m)
        return joined

    def prompt(self, messages, tools=None, **settings) -> tuple[list[int], bool]:
        """(token ids, whether the reply starts inside a thought)."""
        text = self.template.render(self._messages(messages, tools), tools=tools if tools and self.has_tools else None, **self.names, **settings)
        bos = self.names["bos_token"]
        ids = self.words.encode(text, start=not (bos and text.startswith(bos)))
        # Only a mark that ends the prompt opens the reply's thought: one further up is in what somebody wrote.
        return ids, text.rstrip().endswith("<think>")

    def encode(self, messages, tools, settings) -> list[int]:
        """Qwen4: token ids from messages, tools and template settings as Istos serve made them of the request, by its steps."""
        marked, marked_tools, changed = mark_literals(messages, tools, self._marks)
        text = self.template.render(marked, tools=marked_tools, **self.names, **settings)
        text, plain = unmark(text, self._marks) if changed else (text, [])
        return self.words.encode(text, plain=plain)

    def request(self, request: dict, stops=()) -> tuple[list[int], "Reply"]:
        """Every other family: (token ids, the reader of the reply) for a chat request. Raises if it cannot be answered."""
        choice = request.get("tool_choice")
        off = choice == "none" or isinstance(choice, dict) and choice.get("type") == "none"
        tools = None if off else request.get("tools")
        settings = dict(request.get("chat_template_kwargs") or {})
        if taken := {"messages", "tools", "add_generation_prompt", *self.names} & settings.keys():
            raise ValueError("chat_template_kwargs cannot set " + ", ".join(sorted(taken)))
        if effort := request.get("reasoning_effort"):
            settings.update({"enable_thinking": False} if effort in ("off", "none", "minimal") else {"reasoning_effort": effort})
        messages, _ = structured.prepare(request.get("response_format"), request["messages"])
        ids, thinking = self.prompt(messages, tools, **settings)
        return ids, Reply(thinking, tools, stops)


# ---------------------------------------------------------------- out
def _json_calls(text):
    """Every tool call in a run of JSON: objects or lists of them, whatever stands between."""
    decoder, at, found = json.JSONDecoder(strict=False), 0, []
    while (start := min((i for i in (text.find("{", at), text.find("[", at)) if i >= 0), default=-1)) >= 0:
        try:
            value, at = decoder.raw_decode(text, start)
        except ValueError:
            at = start + 1
            continue
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                arguments = item.get("arguments", item.get("parameters", {}))
                found.append((item["name"], arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)))
    return found


def calls_in(text: str, tools) -> list[tuple[str, str]]:
    """(name, arguments as JSON) of each call that a reply holds, in any of the known dialects."""
    schemas = {(tool.get("function") or tool).get("name"): (tool.get("function") or tool).get("parameters") for tool in tools or ()}
    found = []
    bodies = re.findall(r"<tool_call>(.*?)(?:</tool_call>|(?=<tool_call>)|$)", text, re.DOTALL) or [text]
    for body in bodies:
        if "<function=" in body:
            for part in re.findall(r"<function=.*?(?:</function>|$)", body, re.DOTALL):
                name = part[len("<function="):].split(">", 1)[0].strip()
                try:
                    call = parse_call(part, {"parameters": schemas.get(name)})
                except ValueError:   # Cut off in the middle.
                    continue
                found.append((call.name, json.dumps(call.arguments, ensure_ascii=False)))
        elif "<arg_key>" in body or (re.fullmatch(r"\s*[\w.\-]+\s*", body) and body.strip() in schemas):
            name = body.split("<arg_key>", 1)[0].strip()
            properties = (schemas.get(name) or {}).get("properties") or {}
            arguments = {}
            for key, value in re.findall(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)(?:</arg_value>|$)", body, re.DOTALL):
                key = key.strip()
                if (properties.get(key) or {}).get("type") == "string":
                    arguments[key] = value
                    continue
                try:
                    arguments[key] = json.loads(value)
                except ValueError:
                    arguments[key] = value
            found.append((name, json.dumps(arguments, ensure_ascii=False)))
        else:
            found += _json_calls(body)
    return [call for call in found if call[0]]


class Reply:
    """Feed text as it is written; get what to send: {"content"} or {"reasoning_content"} pieces, then the calls at the end."""

    def __init__(self, thinking: bool, tools, stops=()):
        self.tools, self.thinking, self.stops, self.stopped = tools, thinking, tuple(stops), False
        self._held, self._call, self._started, self._trim = "", None, False, False

    def _safe(self, marks):
        """How much of the held text cannot be the start of a mark."""
        cut = len(self._held)
        for mark in marks:
            for n in range(1, len(mark)):
                if self._held.endswith(mark[:n]):
                    cut = min(cut, len(self._held) - n)
        return cut

    def feed(self, text: str, last: bool = False) -> list[dict]:
        out = []
        if self.stopped:
            return out
        if self._call is not None:
            self._call += text
            return out
        self._held += text
        while True:
            if self._trim:   # The blank lines between a thought and the reply.
                self._held = self._held.lstrip("\n")
                self._trim = not self._held
            if not self.thinking and not self._started and self._held.lstrip().startswith("<think>"):
                self._held, self.thinking = self._held.lstrip()[len("<think>"):], True
            marks = ("</think>",) if self.thinking else (*(OPENERS if self.tools else ()), "</think>", *(() if self._started else ("<think>",)), *self.stops)
            hits = [(at, mark) for mark in marks if (at := self._held.find(mark)) >= 0]
            kind = "reasoning_content" if self.thinking else "content"
            if not hits:
                cut = len(self._held) if last else self._safe(marks)
                piece, self._held = self._held[:cut], self._held[cut:]
                if piece:
                    out.append({kind: piece})
                    self._started = self._started or bool(piece.strip())
                return out
            at, mark = min(hits)
            if self._held[:at]:
                out.append({kind: self._held[:at]})
            if mark in self.stops:
                self._held, self.stopped = "", True
                return out
            if mark == "</think>":
                self._held, self.thinking, self._started, self._trim = self._held[at + len(mark):], False, True, True
                continue
            self._call, self._held = self._held[at:], ""
            return out

    def end(self, finish: str | None = None) -> tuple[list[dict], list[dict]]:
        """(last pieces, tool calls)."""
        out = self.feed("", last=True)
        if self._call is None:
            return out, []
        found = calls_in(self._call, self.tools)
        if not found:   # It looked like a call and was not one.
            return [*out, {"content": self._call}], []
        return out, [{"index": i, "id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": name, "arguments": arguments}}
                     for i, (name, arguments) in enumerate(found)]


class Qwen4Reply(Reply):
    """Qwen4's reply when the request has stop texts, which Istos serve does not know: its parser, ended at the first one."""

    def __init__(self, thinking: bool, tools, stops=()):
        super().__init__(thinking, tools, stops)
        self._parser = StreamParser(thinking, tools, stream_tools=False, recover=True)
        self._made = []

    def _sort(self, events) -> list[dict]:
        out = []
        for event in events:
            if self.stopped:
                break
            if event.kind == "tool_call":
                self._made.append(event.call)
            elif event.kind == "reasoning":
                out.append({"reasoning_content": event.text})
            elif event.kind == "content":
                out += self._content(event.text)
        self.thinking = self._parser.state in ("reasoning", "rcall")
        return out

    def _content(self, text: str, last: bool = False) -> list[dict]:
        """The reply's words up to a stop text. What could be the start of one waits."""
        self._held += text
        if hits := [at for mark in self.stops if (at := self._held.find(mark)) >= 0]:
            piece, self._held, self.stopped = self._held[:min(hits)], "", True
        else:
            cut = len(self._held) if last else self._safe(self.stops)
            piece, self._held = self._held[:cut], self._held[cut:]
        return [{"content": piece}] if piece else []

    def feed(self, text: str) -> list[dict]:
        return [] if self.stopped else self._sort(self._parser.feed(text))

    def end(self, finish: str | None = None) -> tuple[list[dict], list[dict]]:
        out = [] if self.stopped else self._sort(self._parser.finish(finish))
        if not self.stopped:
            out += self._content("", last=True)
        return out, [{"index": i, "id": call.id, "type": "function",
                      "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)}} for i, call in enumerate(self._made)]
