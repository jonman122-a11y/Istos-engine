"""Request -> chat-template messages -> prompt text -> token ids.

The behaviour the live assistant relies on, reproduced so that a request renders the same prompt ids it did through
Strata's server (proved by tests/test_oracle_prompt.py):

* OpenAI messages into the template's message form (developer -> system, text parts joined, image parts kept in
  order as {"type": "image", "source": ...} items, history tool calls with their arguments as mappings);
* a system message after the first position becomes a user message in place;
* the same set of tools keeps the order it was first seen in;
* completed assistant turns with no text, image or tool call are left out (the last message always stays);
* literal special-token text inside messages (<think>, </tool_call>, <|im_end|>, ...) is swapped for private-use
  marks before rendering and encoded as ordinary text afterwards;
* the template rendered like transformers' apply_chat_template (sandboxed, trim/lstrip blocks, loopcontrols, a
  tojson that keeps non-ASCII, raise_exception).
"""
from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment


class PromptError(ValueError):
    """A request the prompt cannot be built from (answered with HTTP 400)."""


class TemplateRefused(jinja2.exceptions.TemplateError, ValueError):
    """The chat template raised (raise_exception)."""


# ------------------------------------------------------------------------------------------------ template
class ChatTemplate:
    def __init__(self, path: str | Path | None = None, text: str | None = None):
        """From a file, or from the template's own `text`."""
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=["jinja2.ext.loopcontrols"])

        def _raise(message):
            raise TemplateRefused(message)

        def _tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
                              sort_keys=sort_keys)

        env.globals["raise_exception"] = _raise
        env.filters["tojson"] = _tojson
        self.template = env.from_string(Path(path).read_text(encoding="utf-8") if text is None else text)

    def render(self, messages: list[dict], tools=None, add_generation_prompt: bool = True, **kwargs) -> str:
        last = len(messages) - 1
        kept = [m for i, m in enumerate(messages) if i == last or not _empty_assistant(m)]
        return self.template.render(messages=kept, tools=tools, add_generation_prompt=add_generation_prompt,
                                    **kwargs)


def _empty_assistant(m) -> bool:
    return (isinstance(m, dict) and m.get("role") == "assistant" and not text_of(m.get("content")).strip()
            and not has_image(m.get("content")) and not m.get("tool_calls"))


# ------------------------------------------------------------------------------------------------ content parts
TEXT_KINDS = ("text", "input_text", None)
IMAGE_KINDS = ("image_url", "input_image", "image")


def text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in TEXT_KINDS)


def has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_KINDS for p in content)


def image_source(part: dict) -> str:
    if part.get("type") == "image":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _with_refusals(content):
    """A "refusal" part reads as its text; everything else passes unchanged (unknown parts are left out later)."""
    if not isinstance(content, list) or not any(isinstance(p, dict) and p.get("type") == "refusal" for p in content):
        return content
    return [{"type": "text", "text": p.get("refusal") or ""} if isinstance(p, dict) and p.get("type") == "refusal"
            else p for p in content]


def template_content(content):
    """Text when there is no image; otherwise the template's item list (text and image items, in order)."""
    if not has_image(content):
        return text_of(content)
    items = []
    for p in content:
        if not isinstance(p, dict):
            continue
        kind = p.get("type")
        if kind in IMAGE_KINDS:
            items.append({"type": "image", "source": image_source(p)})
        elif kind in TEXT_KINDS and "text" in p:
            items.append({"type": "text", "text": p.get("text", "")})
    return items


def image_sources(messages: list[dict]) -> list[str]:
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            out.extend(item["source"] for item in content if item.get("type") == "image")
    return out


# ------------------------------------------------------------------------------------------------ effort
_LEVELS = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
           "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}


def effort_to_kwargs(value) -> dict:
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key not in _LEVELS:
        raise PromptError(f"unknown reasoning effort {value!r}: use off, low, medium, high or xhigh")
    level = _LEVELS[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def effort_map(value) -> dict[str, str]:
    """The config's reasoning_effort_map: template level -> the level this model's template takes instead (Qwen4's
    template has xhigh/high/low/off and refuses "medium"). Validated at startup; unknown levels are a config error."""
    if value is None:
        return {}
    known = {v for v in _LEVELS.values() if v is not None}
    if not isinstance(value, dict) or not all(k in known and v in known for k, v in value.items()):
        raise PromptError("reasoning_effort_map must map levels among " + ", ".join(sorted(known)))
    return dict(value)


def apply_effort_map(kwargs: dict, mapping: dict[str, str]) -> dict:
    # Keep high distinct until the selected profile can resolve it. Profiles predating
    # native high treated it as an alias for xhigh, including any configured remap.
    level = kwargs.get("reasoning_effort")
    if level == "high" and level not in mapping:
        return dict(kwargs, reasoning_effort=mapping.get("xhigh", "xhigh"))
    return dict(kwargs, reasoning_effort=mapping[level]) if level in mapping else kwargs


# ------------------------------------------------------------------------------------------------ tools
_TOOL_ORDER: "OrderedDict[frozenset, tuple]" = OrderedDict()
_TOOL_ORDER_LOCK = threading.Lock()
_TOOL_ORDER_MAX = 64


def _tool_body(t: dict) -> dict:
    return t.get("function", t) if t.get("type") == "function" else t


def _stable_order(tools: list[dict]) -> list[dict]:
    if len(tools) < 2:
        return tools
    names = [_tool_body(t)["name"] for t in tools]
    if len(set(names)) != len(names):
        return tools
    key = frozenset(names)
    with _TOOL_ORDER_LOCK:
        first = _TOOL_ORDER.get(key)
        if first is None:
            _TOOL_ORDER[key] = tuple(names)
            while len(_TOOL_ORDER) > _TOOL_ORDER_MAX:
                _TOOL_ORDER.popitem(last=False)
            return tools
        _TOOL_ORDER.move_to_end(key)
    rank = {n: i for i, n in enumerate(first)}
    return sorted(tools, key=lambda t: rank[_tool_body(t)["name"]])


def _objects(value, field: str) -> list[dict]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise PromptError(f"{field} must be a list of objects (a string was sent that is not JSON)") from None
    if not isinstance(value, list) or not all(isinstance(x, dict) for x in value):
        raise PromptError(f"{field} must be a list of objects")
    return value


def request_tools(value) -> list[dict] | None:
    """The request's tools in the template's form ({"name", "description", "parameters"}), or None."""
    if not value:
        return None
    shape = '{"type": "function", "function": {"name": ..., "parameters": {...}}}'
    try:
        tools = _objects(value, "tools")
    except PromptError:
        raise PromptError(f"tools must be a list of tool objects, each {shape}") from None
    for i, t in enumerate(tools):
        body = _tool_body(t)
        if not isinstance(body, dict) or not isinstance(body.get("name"), str) or not body["name"]:
            raise PromptError(f"tools[{i}] has no name: each tool must be {shape}")
        if body.get("parameters") is not None and not isinstance(body["parameters"], dict):
            raise PromptError(f'tools[{i}] ({body["name"]}): "parameters" must be an object (the JSON schema of its '
                              f"parameters), not {type(body['parameters']).__name__}")
    return [_tool_body(t) for t in _stable_order(tools)] or None


def history_arguments(raw) -> dict:
    """A history tool call's arguments as the mapping the template renders."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except ValueError:
            return {"arguments": raw}
        return value if isinstance(value, dict) else {"arguments": raw}
    return {"arguments": json.dumps(raw, ensure_ascii=False)}


# ------------------------------------------------------------------------------------------------ request
def chat_request(req: dict) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions body -> (template messages, template tools, template kwargs)."""
    messages = []
    for m in _objects(req.get("messages"), "messages"):
        role = m.get("role")
        if role == "developer":
            role = "system"
        content = _with_refusals(m.get("content"))
        if role in ("user", "tool", "assistant"):
            out = {"role": role, "content": template_content(content)}
        else:
            out = {"role": role, "content": text_of(content)}
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            calls = []
            for c in _objects(m["tool_calls"], "tool_calls"):
                fn = c.get("function", c)
                if not isinstance(fn, dict):
                    raise PromptError('tool_calls must be a list of objects (each with a "function" object)')
                calls.append({"function": {"name": fn.get("name"), "arguments": history_arguments(fn.get("arguments"))}})
            out["tool_calls"] = calls
        messages.append(out)
    tools = request_tools(req.get("tools"))
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    given = req.get("reasoning_effort")
    kwargs = effort_to_kwargs(given if given is not None and given != "" else reasoning.get("effort"))
    for k, v in (req.get("chat_template_kwargs") or {}).items():
        if k == "enable_thinking" and not v:
            kwargs = {"enable_thinking": False}
        elif k == "reasoning_effort" and "enable_thinking" not in kwargs:
            kwargs.update(effort_to_kwargs(v))
    messages = [dict(m, role="user") if i > 0 and m.get("role") == "system" else m for i, m in enumerate(messages)]
    return messages, tools, kwargs


# ------------------------------------------------------------------------------------------------ literal tags
_FIXED_MARKS = {
    "<think>": "\U000F0E01", "</think>": "\U000F0E02",
    "<|vision_start|>": "\U000F0E03", "<|image_pad|>": "\U000F0E04", "<|vision_end|>": "\U000F0E05",
    "<|video_pad|>": "\U000F0E06",
    "</tool_call>": "\U000F0E07", "<tool_call>": "\U000F0E08", "<tool_response>": "\U000F0E09",
    "</tool_response>": "\U000F0E0A",
}
_TOOL_MARKED = ("</tool_call>", "<tool_call>", "<tool_response>", "</tool_response>")
_CONTROL_MARK_BASE = 0xF0E10


def literal_marks(control_tokens) -> dict[str, str]:
    """Each special text that must stay text inside a message -> its mark; longest first (stable)."""
    marks = dict(_FIXED_MARKS)
    extra = [c for c in control_tokens if c not in _FIXED_MARKS]
    for k, c in enumerate(extra):
        marks[c] = chr(_CONTROL_MARK_BASE + k)
    return dict(sorted(marks.items(), key=lambda kv: -len(kv[0])))


def _swap(text: str, marks: dict) -> str:
    for tag, mark in marks.items():
        text = text.replace(tag, mark)
    return text


def _swap_all(v, marks):
    if isinstance(v, str):
        return _swap(v, marks)
    if isinstance(v, dict):
        return {k: _swap_all(x, marks) for k, x in v.items()}
    if isinstance(v, list):
        return [_swap_all(x, marks) for x in v]
    return v


def _contains(v, marks) -> bool:
    if isinstance(v, str):
        return any(tag in v for tag in marks)
    if isinstance(v, dict):
        return any(_contains(x, marks) for x in v.values())
    if isinstance(v, list):
        return any(_contains(x, marks) for x in v)
    return False


def _is_picture(p) -> bool:
    return isinstance(p, dict) and ("image" in p or "image_url" in p or p.get("type") == "image")


def _messages_contain(messages, marks) -> bool:
    for m in messages:
        if not isinstance(m, dict):
            if _contains(m, marks):
                return True
            continue
        for k, v in m.items():
            if k == "content" and isinstance(v, list):
                if any(_contains(p, marks) for p in v if not _is_picture(p)):
                    return True
            elif _contains(v, marks):
                return True
    return False


_OPEN_RESULT, _CLOSE_RESULT = "<tool_response>", "</tool_response>"


def _wrapped_result(content, marks):
    """A user message that is exactly <tool_response>...</tool_response> keeps that outer pair as real markers."""
    o, c = _OPEN_RESULT, _CLOSE_RESULT

    def rebuild(text, opens, closes):
        a = text.index(o) + len(o) if opens else 0
        b = text.rindex(c) if closes else len(text)
        head = _swap(text[:a - len(o)], marks) + o if opens else ""
        tail = c + _swap(text[b + len(c):], marks) if closes else ""
        return head + _swap(text[a:b], marks) + tail

    def framed(body):
        return len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c)

    if isinstance(content, str):
        return rebuild(content, True, True) if framed(content.strip()) else None
    if not (isinstance(content, list) and content and all(isinstance(x, dict) and "text" in x for x in content)):
        return None
    texts = [x["text"] for x in content]
    if not all(isinstance(t, str) for t in texts) or not framed("".join(texts).strip()):
        return None
    if not (texts[0].lstrip().startswith(o) and texts[-1].rstrip().endswith(c)):
        return None
    if len(content) == 1:
        return [{**content[0], "text": rebuild(texts[0], True, True)}]
    return ([{**content[0], "text": rebuild(texts[0], True, False)}]
            + [_swap_all(x, marks) for x in content[1:-1]]
            + [{**content[-1], "text": rebuild(texts[-1], False, True)}])


def mark_literals(messages, tools, marks):
    """-> (messages, tools, changed): literal special texts swapped for marks (assistant messages keep their own
    tool-call tags, and a leading <think>...</think> block keeps its two markers)."""
    if not _messages_contain(messages, marks) and not _contains(tools, marks):
        return messages, tools, False
    own = {t: v for t, v in marks.items() if t not in _TOOL_MARKED}
    out = []
    for m in messages:
        original = m.get("content")
        role = m.get("role")
        use = own if role == "assistant" else marks
        new = {k: (v if k == "role" else _swap_all(v, use)) for k, v in m.items()}
        if role == "user":
            kept = _wrapped_result(original, marks)
            if kept is not None:
                new["content"] = kept
        if role == "assistant" and isinstance(original, str) and original.lstrip().startswith("<think>") \
                and "</think>" in original:
            a = original.index("<think>") + len("<think>")
            b = original.index("</think>")
            new["content"] = original[:a] + _swap(original[a:b], own) + "</think>" + \
                _swap(original[b + len("</think>"):], own)
        out.append(new)
    return out, _swap_all(tools, marks), True


def unmark(prompt: str, marks: dict) -> tuple[str, list[tuple[int, int]]]:
    back = {v: k for k, v in marks.items()}
    pattern = re.compile("|".join(map(re.escape, back)))
    pieces, spans, pos, length = [], [], 0, 0
    for m in pattern.finditer(prompt):
        pieces.append(prompt[pos:m.start()])
        length += m.start() - pos
        tag = back[m.group(0)]
        pieces.append(tag)
        spans.append((length, length + len(tag)))
        length += len(tag)
        pos = m.end()
    pieces.append(prompt[pos:])
    return "".join(pieces), spans


# ------------------------------------------------------------------------------------------------ builder
IMAGE_PAD = "<|image_pad|>"
VISION_START = "<|vision_start|>"


class PromptBuilder:
    def __init__(self, tokenizer, template: ChatTemplate):
        self.tok = tokenizer
        self.template = template
        self.marks = literal_marks(getattr(tokenizer, "control_tokens", ()))
        self.pad = tokenizer.encode(IMAGE_PAD, parse_special=True)[0]
        self.vision_start = tokenizer.encode(VISION_START, parse_special=True)[0]

    def render(self, messages, tools, kwargs) -> str:
        return self.template.render(messages, tools=tools, **kwargs)

    def prompt_text(self, messages, tools, kwargs) -> tuple[str, list[tuple[int, int]]]:
        """The rendered prompt and the spans of it that are literal text (special tokens' spelling in messages)."""
        marked, marked_tools, changed = mark_literals(messages, tools, self.marks)
        text = self.render(marked, marked_tools, kwargs)
        return unmark(text, self.marks) if changed else (text, [])

    def encode(self, messages, tools, kwargs) -> list[int]:
        text, plain = self.prompt_text(messages, tools, kwargs)
        return self.tok.encode(text, parse_special=True, plain=plain)

    def expand_images(self, ids: list[int], counts: list[int]) -> list[int]:
        """One <|image_pad|> after <|vision_start|> per picture -> that picture's run of pad tokens."""
        literal = None
        out, k = [], 0
        for j, t in enumerate(ids):
            if t == self.pad and j > 0 and ids[j - 1] == self.vision_start:
                if k == len(counts):
                    raise PromptError("the prompt and its images do not match")
                out += [self.pad] * counts[k]
                k += 1
            elif t == self.pad:
                if literal is None:
                    literal = self.tok.encode(IMAGE_PAD, parse_special=False)
                out += literal
            else:
                out.append(t)
        if k != len(counts):
            raise PromptError("the prompt and its images do not match")
        return out
