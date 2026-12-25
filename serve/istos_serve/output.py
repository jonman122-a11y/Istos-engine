"""Incremental parsing of the model's text into reasoning, answer text and tool calls.

The model writes `<think>`-reasoning (the template opens the block itself), then the answer, with tool calls in
the template's XML form:

    <tool_call>
    <function=NAME>
    <parameter=P>
    VALUE
    </parameter>
    </function>
    </tool_call>

Feed text deltas; get events. Rules (equal, event for event in effect, to what the assistant saw through Strata's
server; tests/test_oracle_output.py compares them):

* a tag split across deltas is held back until it is decided, so no client ever sees `</thi` or `<tool_`;
* `</think>` written right after a quote or backtick and followed by anything but a line break is quoted text;
* a `<tool_call>` inside the reasoning (tools declared, at the start of a line outside code) is held whole; a
  complete call of a declared tool is delivered only when nothing but whitespace or more calls follows it before
  `</think>` or a natural end of the turn; otherwise it goes back out as reasoning text;
* in the answer, `<tool_call>` inside a code fence or inline code is text; `<tool_call>` followed by anything but
  `<function=` is text;
* a parameter value ends at the first `</parameter>` followed by `<parameter=` or `</function>`, so values may
  contain the tags themselves; values are typed from the tool's JSON schema;
* with `recover` (the config's tool_call_recovery): `<tool_call><parameter=NAME>` (a declared tool) opens a call to
  NAME, a JSON object inside the wrapper is a call, a bare `<function=NAME>` at the start of a line outside code is
  a call, and a second `<function=` inside one wrapper is a second call;
* calls stream: "tool_start" (name and id) as soon as the name is known, then "tool_args" pieces of the JSON
  arguments (string values as they arrive, others once complete), then "tool_call" with the parsed call.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field

THINK_CLOSE = "</think>"
CALL_OPEN = "<tool_call>"
CALL_CLOSE = "</tool_call>"
FUNC_OPEN = "<function="
FUNC_CLOSE = "</function>"
PARAM_OPEN = "<parameter="
PARAM_CLOSE = "</parameter>"

THINK_CALL_LIMIT = 32768        # how much of a <tool_call> inside the reasoning is held before giving up on it


def new_call_id() -> str:
    return "call_" + uuid.uuid4().hex[:24]


@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=new_call_id)


@dataclass
class Event:
    kind: str                    # reasoning | content | tool_start | tool_args | tool_call
    text: str = ""
    call: ToolCall | None = None


# ------------------------------------------------------------------------------------------------ call bodies
def value_end(text: str, final: bool = False) -> int:
    """Index of the `</parameter>` that ends the value at the start of `text`: -1 none yet, -2 a candidate whose
    follower has not arrived (accepted when `final`)."""
    at = text.find(PARAM_CLOSE)
    while at >= 0:
        rest = text[at + len(PARAM_CLOSE):].lstrip()
        if rest.startswith(PARAM_OPEN) or rest.startswith(FUNC_CLOSE):
            return at
        if not rest or PARAM_OPEN.startswith(rest) or FUNC_CLOSE.startswith(rest):
            return at if final else -2
        at = text.find(PARAM_CLOSE, at + 1)
    return -1


def _walk_params(text: str, pos: int) -> tuple[str, int]:
    """Walk parameters from `pos` (just after the function's `>`). -> (what stopped the walk, position):
    ("close", at `</function>`), ("more", -1: incomplete), ("other", at the unexpected text)."""
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith(PARAM_OPEN):
            gt = text.find(">", pos)
            if gt < 0:
                return "more", -1
            end = value_end(text[gt + 1:])
            if end < 0:
                return "more", -1
            pos = gt + 1 + end + len(PARAM_CLOSE)
        elif s.startswith(FUNC_CLOSE):
            return "close", pos
        elif not s or PARAM_OPEN.startswith(s) or FUNC_CLOSE.startswith(s):
            return "more", pos
        else:
            return "other", pos


def body_end(text: str) -> int:
    """Where the call body in `text` ends: the index of its `</tool_call>`; -1 while incomplete."""
    s = text.lstrip()
    if not s.startswith(FUNC_OPEN):
        return -1 if FUNC_OPEN.startswith(s) else text.find(CALL_CLOSE)
    gt = text.find(">", len(text) - len(s))
    if gt < 0:
        return -1
    how, pos = _walk_params(text, gt + 1)
    if how == "more":
        return -1
    if how == "other":
        return text.find(CALL_CLOSE, pos)
    after = text[pos + len(FUNC_CLOSE):]
    s = after.lstrip()
    if s.startswith(CALL_CLOSE):
        return pos + len(FUNC_CLOSE) + len(after) - len(s)
    return -1 if CALL_CLOSE.startswith(s) else text.find(CALL_CLOSE, pos)


def function_span(text: str) -> int:
    """Just past the `</function>` of a `<function=...>` at the start of `text`; -1 when not complete."""
    s = text.lstrip()
    if not s.startswith(FUNC_OPEN):
        return -1
    gt = text.find(">", len(text) - len(s))
    if gt < 0:
        return -1
    how, pos = _walk_params(text, gt + 1)
    return pos + len(FUNC_CLOSE) if how == "close" else -1


def value_kind(spec) -> str:
    """"string" (kept as written), "nullable" (string, or null for `null`) or "json" (decoded when it parses)."""
    if not isinstance(spec, dict):
        return "json"
    t = spec.get("type")
    kinds = [t] if isinstance(t, str) else list(t) if isinstance(t, list) else []
    for key in ("anyOf", "oneOf"):
        for branch in spec.get(key) or []:
            bt = branch.get("type") if isinstance(branch, dict) else None
            kinds += [bt] if isinstance(bt, str) else list(bt) if isinstance(bt, list) else []
    choices = spec.get("enum")
    if not kinds and isinstance(choices, list) and choices and all(isinstance(c, str) for c in choices):
        return "string"
    if "string" not in kinds:
        return "json"
    return "nullable" if "null" in kinds else "string"


def _not_json(name: str):
    raise ValueError(name + " is not JSON")


def typed(value: str, kind: str):
    if kind == "string":
        return value
    if kind == "nullable":
        return None if value.strip() == "null" else value
    try:
        return json.loads(value, parse_constant=_not_json)   # NaN and Infinity stay words: no client could read them
    except ValueError:
        return value


def _object_body(text: str):
    s = text.strip()
    if s.endswith(FUNC_CLOSE):
        s = s[:-len(FUNC_CLOSE)].rstrip()
    if not s.startswith("{"):
        return None
    try:
        v = json.loads(s)
    except ValueError:
        return None
    return v if isinstance(v, dict) else None


def _properties(schema) -> dict:
    return ((schema or {}).get("parameters") or {}).get("properties") or {}


def parse_call(body: str, schema: dict | None = None) -> ToolCall:
    """A complete `<function=NAME>...</function>` body -> ToolCall (ValueError when it is not one)."""
    body = body.strip()
    if not body.startswith(FUNC_OPEN) or ">" not in body:
        raise ValueError("malformed tool call: " + body[:80])
    gt = body.index(">")
    name = body[len(FUNC_OPEN):gt].strip()
    rest = body[gt + 1:]
    props = _properties(schema)
    if PARAM_OPEN not in rest:
        whole = _object_body(rest)
        if whole is not None:
            return ToolCall(name=name, arguments=whole)
    args = {}
    while PARAM_OPEN in rest:
        rest = rest[rest.index(PARAM_OPEN) + len(PARAM_OPEN):]
        pname = rest[:rest.index(">")]
        rest = rest[rest.index(">") + 1:]
        end = value_end(rest, final=True)
        value, rest = (rest[:end], rest[end + len(PARAM_CLOSE):]) if end >= 0 else (rest, "")
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        args[pname] = typed(value, value_kind(props.get(pname)))
    return ToolCall(name=name, arguments=args)


_FENCE_JSON = re.compile(r"```[ \t]*(?:json)?[ \t]*\r?\n\s*", re.I)


def json_call(body: str, schemas: dict) -> ToolCall | None:
    body = body.strip()
    m = _FENCE_JSON.match(body)
    if m:
        body = body[m.end():].rstrip()
        if body.endswith("```"):
            body = body[:-3]
    try:
        obj = json.loads(body)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or obj["name"] not in schemas:
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if args is None:
        args = {}
    return ToolCall(name=obj["name"], arguments=args) if isinstance(args, dict) else None


def _held_suffix(text: str, tags) -> int:
    """Length of the longest end of `text` that is a proper start of one of `tags`."""
    best = 0
    for tag in tags:
        for n in range(min(len(tag) - 1, len(text)), best, -1):
            if text.endswith(tag[:n]):
                best = n
                break
    return best


# ------------------------------------------------------------------------------------------------ code tracking
class _CodeState:
    """Which code context the text written so far leaves the next character in (fence, current line, backticks of
    the current paragraph)."""

    __slots__ = ("fence", "line", "ticks")

    def __init__(self):
        self.fence, self.line, self.ticks = "", "", 0

    def copy(self) -> "_CodeState":
        c = _CodeState()
        c.fence, c.line, c.ticks = self.fence, self.line, self.ticks
        return c

    def advance(self, text: str) -> str:
        if "\n" not in text:
            self.line += text
            return text
        parts = text.split("\n")
        for whole in parts[:-1]:
            line = self.line + whole
            self.line = ""
            s = line.lstrip()
            if self.fence:
                if s.startswith(self.fence * 3):
                    self.fence = ""
            elif s[:3] in ("```", "~~~") and s[0] * 3 not in s[3:]:
                self.fence = s[0]
            elif not s:
                self.ticks = 0
            else:
                self.ticks += line.count("`")
        self.line += parts[-1]
        return text

    def line_start(self) -> bool:
        return not self.fence and not self.line.strip() and self.ticks % 2 == 0

    def in_code(self) -> bool:
        return bool(self.fence) or (self.ticks + self.line.count("`")) % 2 == 1


# ------------------------------------------------------------------------------------------------ parser
THINK, THINK_CALL, ANSWER, CALL, JSON_CALL = "reasoning", "rcall", "content", "call", "json"


class StreamParser:
    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True,
                 recover: bool = False):
        self.mode = THINK if thinking else ANSWER
        self.buf = ""
        self.after_block = False         # strip the newlines that follow </think> or a call
        self.schemas = {t.get("name"): t for t in tools or []}
        self.stream_tools = stream_tools
        self.recover = recover
        self.code = _CodeState()
        self.waiting: list[list] = []    # [raw text, ToolCall | None] calls written inside the reasoning
        self.rescued = 0
        self.refused = 0
        self.bare = False                # the current call opened with <function= alone
        self.chained = False             # another call follows this one inside the same wrapper
        self._stream_reset()

    # the names other code reads
    @property
    def state(self) -> str:
        return self.mode

    @property
    def pending(self):
        return self.waiting

    # ---------------------------------------------------------------- helpers
    def _out(self, kind: str, text: str) -> Event:
        self.code.advance(text)
        return Event(kind, text)

    def _line_start_at(self, p: int) -> bool:
        probe = self.code.copy()
        probe.advance(self.buf[:p])
        return probe.line_start()

    def _opens_as(self, after: str) -> str:
        """recover: what `<tool_call>` followed by `after` opens: call | param | json | wait | text."""
        if after.startswith(FUNC_OPEN):
            return "call"
        if after.startswith(PARAM_OPEN):
            gt = after.find(">")
            if gt < 0:
                return "text" if "\n" in after else "wait"
            return "param" if after[len(PARAM_OPEN):gt] in self.schemas else "text"
        if after.startswith("{"):
            return "json" if self.schemas else "text"
        if after.startswith("```") or (after and "```".startswith(after)):
            m = _FENCE_JSON.match(after)
            if m:
                rest = after[m.end():]
                if rest.startswith("{"):
                    return "json" if self.schemas else "text"
                return "text" if rest else "wait"
            return "text" if "\n" in after else "wait"
        if not after or FUNC_OPEN.startswith(after) or PARAM_OPEN.startswith(after):
            return "wait"
        return "text"

    def _bare_function(self) -> tuple[int, bool]:
        p = self.buf.find(FUNC_OPEN)
        while p >= 0:
            if self._line_start_at(p):
                gt = self.buf.find(">", p)
                name = self.buf[p + len(FUNC_OPEN):gt if gt >= 0 else len(self.buf)]
                if gt < 0 and not any(ch.isspace() for ch in name):
                    return p, False
                if gt >= 0 and name in self.schemas:
                    return p, True
            p = self.buf.find(FUNC_OPEN, p + 1)
        return -1, False

    def _quoted_close(self, i: int):
        before = self.buf[i - 1] if i else self.code.line[-1:]
        if before not in ('"', "'", "`"):
            return False
        after = self.buf[i + len(THINK_CLOSE):]
        if not after:
            return None
        return after[0] not in "\r\n"

    def _settle(self, deliver: bool) -> list[Event]:
        out = []
        for raw, call in self.waiting:
            if call is not None and deliver:
                out.append(Event("tool_call", call=call))
                self.rescued += 1
            else:
                if call is not None:
                    self.refused += 1
                if raw:
                    out.append(self._out("reasoning", raw))
        self.waiting = []
        return out

    # ---------------------------------------------------------------- streamed call view
    def _stream_reset(self):
        self.s_pos = 0
        self.s_state = "name"
        self.s_call: ToolCall | None = None
        self.s_first = True
        self.s_started = False
        self.s_kinds: dict = {}
        self.s_param = ""

    def _stream(self) -> list[Event]:
        out: list[Event] = []

        def piece(text):
            if text:
                out.append(Event("tool_args", text, call=self.s_call))

        while True:
            rest = self.buf[self.s_pos:]
            st = self.s_state
            if st == "name":
                a = rest.find(FUNC_OPEN)
                b = rest.find(">", a + len(FUNC_OPEN)) if a >= 0 else -1
                if b < 0:
                    return out
                name = rest[a + len(FUNC_OPEN):b].strip()
                self.s_call = ToolCall(name=name, arguments={})
                self.s_kinds = {k: value_kind(v) for k, v in _properties(self.schemas.get(name)).items()}
                out.append(Event("tool_start", call=self.s_call))
                piece("{")
                self.s_pos += b + 1
                self.s_state = "between"
            elif st == "between":
                s = rest.lstrip()
                self.s_pos += len(rest) - len(s)
                if s.startswith(PARAM_OPEN):
                    b = s.find(">")
                    if b < 0:
                        return out
                    self.s_param = s[len(PARAM_OPEN):b]
                    piece(("" if self.s_first else ",") + json.dumps(self.s_param) + ":")
                    self.s_first = False
                    self.s_pos += b + 1
                    if self.s_kinds.get(self.s_param, "json") == "string":
                        piece('"')
                        self.s_state, self.s_started = "string", False
                    else:
                        self.s_state = "value"
                elif s.startswith(FUNC_CLOSE):
                    piece("}")
                    self.s_pos += len(FUNC_CLOSE)
                    self.s_state = "done"
                elif self.s_first and s.startswith("{"):
                    end = s.find(FUNC_CLOSE)
                    if end < 0:
                        return out
                    whole = _object_body(s[:end])
                    piece(json.dumps(whole, ensure_ascii=False)[1:] if whole else "}")
                    self.s_first = False
                    self.s_pos += end + len(FUNC_CLOSE)
                    self.s_state = "done"
                else:
                    return out
            elif st == "string":
                if not self.s_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":
                        self.s_pos += 1
                        rest = rest[1:]
                    self.s_started = True
                end = value_end(rest)
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n"):
                        value = value[:-1]
                    piece(json.dumps(value)[1:-1] + '"')
                    self.s_pos += end + len(PARAM_CLOSE)
                    self.s_state = "between"
                    continue
                safe = rest.find(PARAM_CLOSE) if end == -2 else len(rest) - _held_suffix(rest, (PARAM_CLOSE,))
                if safe > 0 and rest[safe - 1] == "\n":
                    safe -= 1
                if safe > 0:
                    piece(json.dumps(rest[:safe])[1:-1])
                    self.s_pos += safe
                return out
            elif st == "value":
                end = value_end(rest)
                if end < 0:
                    return out
                value = rest[:end]
                if value.startswith("\n"):
                    value = value[1:]
                if value.endswith("\n"):
                    value = value[:-1]
                piece(json.dumps(typed(value, self.s_kinds.get(self.s_param, "json")), ensure_ascii=False))
                self.s_pos += end + len(PARAM_CLOSE)
                self.s_state = "between"
            else:
                return out

    def _stream_close(self) -> list[Event]:
        if self.s_call is None or self.s_state == "done":
            return []
        tail = ""
        if self.s_state == "string":
            tail = '"'
        elif self.s_state == "value":
            tail = json.dumps(self.buf[self.s_pos:].strip("\n"))
        self.s_state = "done"
        return [Event("tool_args", tail + "}", call=self.s_call)]

    # ---------------------------------------------------------------- feeding
    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        step = {THINK_CALL: self._step_think_call, THINK: self._step_think, ANSWER: self._step_answer,
                JSON_CALL: self._step_json, CALL: self._step_call}
        while True:
            if not step[self.mode](out):
                return out

    def _step_think_call(self, out) -> bool:
        body = self.buf[len(CALL_OPEN):]
        end, close = body_end(body), body.find(THINK_CLOSE)
        if end >= 0 and (close < 0 or close >= end):
            call = None
            try:
                name = body[:end].strip()[len(FUNC_OPEN):].split(">", 1)[0].strip()
                if name in self.schemas:
                    call = parse_call(body[:end], self.schemas.get(name))
            except ValueError:
                pass
            raw = self.buf[:len(CALL_OPEN) + end + len(CALL_CLOSE)]
            if call is not None or self.waiting:
                self.waiting.append([raw, call])
            else:
                out.append(self._out("reasoning", raw))
            self.buf = body[end + len(CALL_CLOSE):]
            self.mode = THINK
            return True
        if close >= 0:
            out += self._settle(False)
            out.append(self._out("reasoning", self.buf[:len(CALL_OPEN) + close]))
            self.buf = body[close:]
            self.mode = THINK
            return True
        if len(body) > THINK_CALL_LIMIT:
            out += self._settle(False)
            out.append(self._out("reasoning", self.buf))
            self.buf = ""
            self.mode = THINK
            return True
        return False

    def _step_think(self, out) -> bool:
        if self.waiting:
            s = self.buf.lstrip()
            if len(s) < len(self.buf):
                self.waiting[-1][0] += self.buf[:len(self.buf) - len(s)]
                self.buf = s
            if not self.buf:
                return False
            if self.buf.startswith(CALL_OPEN):
                self.mode = THINK_CALL
            elif self.buf.startswith(THINK_CLOSE):
                out += self._settle(True)
            elif CALL_OPEN.startswith(self.buf) or THINK_CLOSE.startswith(self.buf):
                return False
            else:
                out += self._settle(False)
            return True
        i = self.buf.find(THINK_CLOSE)
        c = self.buf.find(CALL_OPEN) if self.schemas else -1
        if c >= 0 and (i < 0 or c < i):
            if c:
                out.append(self._out("reasoning", self.buf[:c]))
            if self.code.line_start():
                self.buf = self.buf[c:]
                self.mode = THINK_CALL
            else:
                out.append(self._out("reasoning", CALL_OPEN))
                self.buf = self.buf[c + len(CALL_OPEN):]
            return True
        if i < 0:
            keep = _held_suffix(self.buf, (THINK_CLOSE, CALL_OPEN) if self.schemas else (THINK_CLOSE,))
            if len(self.buf) > keep:
                out.append(self._out("reasoning", self.buf[:len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep:]
            return False
        quoted = self._quoted_close(i)
        if quoted is None:
            if i:
                out.append(self._out("reasoning", self.buf[:i]))
                self.buf = self.buf[i:]
            return False
        if quoted:
            out.append(self._out("reasoning", self.buf[:i + len(THINK_CLOSE)]))
            self.buf = self.buf[i + len(THINK_CLOSE):]
            return True
        if i:
            out.append(self._out("reasoning", self.buf[:i]))
        self.buf = self.buf[i + len(THINK_CLOSE):]
        self.mode, self.after_block = ANSWER, True
        self.code = _CodeState()
        return True

    def _text_before(self, end: int) -> int:
        """`end` moved back over the newlines right before it."""
        while end > 0 and self.buf[end - 1] == "\n":
            end -= 1
        return end

    def _step_answer(self, out) -> bool:
        if self.after_block:
            s = self.buf.lstrip("\n")
            if not s:
                self.buf = ""
                return False
            self.buf, self.after_block = s, False
        i = self.buf.find(CALL_OPEN)
        b, decided = self._bare_function() if self.recover and self.schemas else (-1, False)
        if b >= 0 and (i < 0 or b < i):
            j = self._text_before(b)
            if j > 0 and self.buf[:j].strip():
                out.append(self._out("content", self.buf[:j]))
            if not decided:
                self.buf = self.buf[j:]
                return False
            self.buf = self.buf[b:]
            self.mode, self.bare = CALL, True
            return True
        if i < 0:
            j = len(self.buf) - _held_suffix(self.buf, (CALL_OPEN,))
            if self.recover and self.schemas:
                k = self.buf.rfind("\n") + 1
                tail = self.buf[k:]
                if tail and FUNC_OPEN.startswith(tail) and self._line_start_at(k):
                    j = min(j, k)
            j = self._text_before(j)
            if j > 0:
                out.append(self._out("content", self.buf[:j]))
                self.buf = self.buf[j:]
            return False
        probe = self.code.copy()
        probe.advance(self.buf[:i])
        if probe.in_code():
            out.append(self._out("content", self.buf[:i + len(CALL_OPEN)]))
            self.buf = self.buf[i + len(CALL_OPEN):]
            return True
        after = self.buf[i + len(CALL_OPEN):].lstrip()
        kind = self._opens_as(after) if self.recover else None
        if kind in ("param", "json"):
            if i and self.buf[:i].strip():
                out.append(self._out("content", self.buf[:i].rstrip("\n")))
            rest = self.buf[i + len(CALL_OPEN):]
            if kind == "param":
                at = len(rest) - len(after)
                rest = rest[:at] + FUNC_OPEN + after[len(PARAM_OPEN):]
            self.buf = rest
            self.mode = CALL if kind == "param" else JSON_CALL
            return True
        if kind == "wait":
            after = ""
        if after and not after.startswith(FUNC_OPEN) and not FUNC_OPEN.startswith(after):
            out.append(self._out("content", self.buf[:i + len(CALL_OPEN)]))
            self.buf = self.buf[i + len(CALL_OPEN):]
            return True
        if not after.startswith(FUNC_OPEN):
            j = self._text_before(i)
            if j > 0:
                out.append(self._out("content", self.buf[:j]))
                self.buf = self.buf[j:]
            return False
        if i and self.buf[:i].strip():
            out.append(self._out("content", self.buf[:i].rstrip("\n")))
        self.buf = self.buf[i + len(CALL_OPEN):]
        self.mode = CALL
        return True

    def _step_json(self, out) -> bool:
        i = self.buf.find(CALL_CLOSE)
        if i < 0:
            return False
        call = json_call(self.buf[:i].strip(), self.schemas)
        if call is None:
            out.append(self._out("content", CALL_OPEN + self.buf[:i + len(CALL_CLOSE)]))
        else:
            out.append(Event("tool_call", call=call))
        self.buf = self.buf[i + len(CALL_CLOSE):]
        self.mode, self.after_block = ANSWER, call is not None
        return True

    def _step_call(self, out) -> bool:
        cut = None
        if self.bare:
            i = function_span(self.buf)
            if i >= 0:
                after = self.buf[i:].lstrip()
                if after.startswith(CALL_CLOSE):
                    cut = len(self.buf[i:]) - len(after) + len(CALL_CLOSE)
                elif after and not CALL_CLOSE.startswith(after):
                    cut = 0
        else:
            i = body_end(self.buf)
            if i >= 0:
                cut = len(CALL_CLOSE)
            if self.recover:
                f = function_span(self.buf)
                nxt = self.buf[f:].lstrip() if f >= 0 else ""
                if nxt.startswith(PARAM_OPEN) and self._opens_as(nxt) == "param":
                    at = len(self.buf) - len(nxt)
                    self.buf = self.buf[:at] + FUNC_OPEN + nxt[len(PARAM_OPEN):]
                    nxt = self.buf[at:]
                if nxt.startswith(FUNC_OPEN):
                    i, cut, self.chained = f, 0, True
        if self.stream_tools:
            if i >= 0:
                whole = self.buf
                self.buf = whole[:i]
                out += self._stream()
                out += self._stream_close()
                self.buf = whole
            else:
                out += self._stream()
        if i < 0 or cut is None:
            return False
        body = self.buf[:i]
        self.buf = self.buf[i + cut:]
        chained, self.chained = self.chained, False
        out += self._complete(body)
        if chained and out[-1].kind == "tool_call":
            self.mode, self.after_block = CALL, False
        return True

    def _complete(self, body: str) -> list[Event]:
        name = body.strip()[len(FUNC_OPEN):].split(">", 1)[0].strip()
        bare, self.bare = self.bare, False
        try:
            call = parse_call(body, self.schemas.get(name))
        except ValueError:
            if not self.recover:
                raise
            self._stream_reset()
            self.mode = ANSWER
            return [self._out("content", body if bare else CALL_OPEN + body + CALL_CLOSE)]
        if self.s_call is not None:
            call.id = self.s_call.id
        self._stream_reset()
        self.mode, self.after_block = ANSWER, True
        return [Event("tool_call", call=call)]

    def finish(self, reason: str | None = None) -> list[Event]:
        out: list[Event] = []
        if self.waiting:
            out += self._settle(reason in (None, "stop") and self.mode == THINK and not self.buf)
        if self.mode == CALL and self.bare and function_span(self.buf) >= 0:
            i = function_span(self.buf)
            body, rest = self.buf[:i], self.buf[i:].strip()
            self.buf = ""
            out += self._complete(body)
            if rest and not CALL_CLOSE.startswith(rest):
                out.append(self._out("content", rest))
            return out
        if self.mode == CALL and self.stream_tools and self.s_call is not None:
            out += self._stream()
            if self.s_state == "done":
                out.append(Event("tool_call", call=self.s_call))
            self.buf = ""
            self._stream_reset()
            return out
        if self.mode == JSON_CALL and reason in (None, "stop"):   # a whole call without its closing tag
            call = json_call(self.buf, self.schemas)
            if call is not None:
                self.buf = ""
                return out + [Event("tool_call", call=call)]
        if self.mode == THINK and self.buf == THINK_CLOSE:
            self.buf, self.mode = "", ANSWER
        if self.buf:
            kind = "reasoning" if self.mode in (THINK, THINK_CALL) else "content"
            text = CALL_OPEN + self.buf if self.mode in (CALL, JSON_CALL) and not self.bare else self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out
