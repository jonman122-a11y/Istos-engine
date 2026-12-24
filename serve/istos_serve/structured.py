"""response_format json_object / json_schema: a directive in the prompt, the answer validated before delivery.

There is no grammar decoder: an answer that is not valid is an error (HTTP 502, or an SSE `error` event), with type and
code "structured_output_failed" and the rejected text, never a silent retry.
"""
from __future__ import annotations

import json
import os

RAW_LIMIT = 262144
DIRECTIVE_POSITION = os.environ.get("STRATA_FORMAT_DIRECTIVE_POSITION", "system")

DIRECTIVE = ("OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. "
             "No Markdown, headings, code fences, commentary, or text outside the JSON. "
             "Use every required field, correct types, and only allowed fields. "
             "Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n")


class StructuredOutputFailed(RuntimeError):
    def __init__(self, message: str, raw_output=None, finish_reason=None):
        super().__init__(message)
        text = raw_output if isinstance(raw_output, str) else ("" if raw_output is None else str(raw_output))
        self.raw_output = text[:RAW_LIMIT]
        self.truncated = len(text) > RAW_LIMIT
        self.finish_reason = finish_reason
        self.stop_detail = None

    def body(self) -> dict:
        b = {"type": "structured_output_failed", "code": "structured_output_failed", "message": str(self),
             "raw_output": self.raw_output, "finish_reason": self.finish_reason}
        if self.stop_detail:
            b["stop_detail"] = self.stop_detail
        if self.truncated:
            b["raw_output_truncated"] = True
        return b


class _OneObject:
    def iter_errors(self, value):
        if not isinstance(value, dict):
            yield _NotObject()


class _NotObject:
    absolute_path = ()
    message = "the answer is not a JSON object"


def _accepts_objects_only(node, root, seen=()) -> bool:
    if not isinstance(node, dict):
        return False
    if node.get("type") == "object":
        return True
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#") and ref not in seen:
        target = root
        for part in ref[1:].split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or part not in target:
                return False
            target = target[part]
        return _accepts_objects_only(target, root, seen + (ref,))
    for key in ("anyOf", "oneOf"):
        branches = node.get(key)
        if isinstance(branches, list) and branches and all(_accepts_objects_only(b, root, seen) for b in branches):
            return True
    branches = node.get("allOf")
    return isinstance(branches, list) and any(_accepts_objects_only(b, root, seen) for b in branches)


def _local_refs_only(node) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("$ref", "$dynamicRef") and isinstance(v, str) and not v.startswith("#"):
                raise ValueError("response_format supports only local schema references (#...)")
            _local_refs_only(v)
    elif isinstance(node, list):
        for v in node:
            _local_refs_only(v)


def prepare(response_format, messages: list[dict]):
    """-> (messages with the directive, validator or None)."""
    if response_format is None:
        return messages, None
    if not isinstance(response_format, dict):
        raise ValueError("response_format must be an object")
    kind = response_format.get("type")
    if kind == "text":
        return messages, None
    if kind == "json_object":
        schema, use_jsonschema = {"type": "object"}, False
    elif kind == "json_schema":
        spec = response_format.get("json_schema")
        if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
            raise ValueError("response_format.json_schema needs a schema object")
        if not isinstance(spec.get("name"), str) or not spec["name"]:
            raise ValueError("response_format.json_schema needs a name")
        if "strict" in spec and not isinstance(spec["strict"], bool):
            raise ValueError("response_format.json_schema.strict must be boolean")
        schema = spec["schema"]
        if not _accepts_objects_only(schema, schema):
            raise ValueError("response_format schema must accept only JSON objects at its root "
                             "(type object, or anyOf/oneOf of object schemas)")
        use_jsonschema = True
    else:
        raise ValueError("response_format.type must be text, json_object or json_schema")
    _local_refs_only(schema)
    validator = _OneObject()
    if use_jsonschema:
        from jsonschema import validators
        from jsonschema.exceptions import SchemaError
        from referencing import Registry
        from referencing.exceptions import NoSuchResource

        def no_remote(uri):
            raise NoSuchResource(ref=uri)

        try:
            cls = validators.validator_for(schema)
            cls.check_schema(schema)
            validator = cls(schema, registry=Registry(retrieve=no_remote))
        except SchemaError as e:
            raise ValueError(f"invalid response_format schema: {e.message}") from e
    text = DIRECTIVE + json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    messages = [dict(m) for m in messages]

    def append(m):
        content = m.get("content") or ""
        m["content"] = content + [{"type": "text", "text": text}] if isinstance(content, list) \
            else content + "\n\n" + text

    if DIRECTIVE_POSITION == "user" and messages and messages[-1].get("role") == "user":
        append(messages[-1])
    elif messages and messages[0].get("role") == "system":
        append(messages[0])
    else:
        messages.insert(0, {"role": "system", "content": text})
    return messages, validator


def _first_object(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    if s.startswith("```"):
        nl = s.find("\n")
        if nl != -1:
            close = s.find("```", nl + 1)
            if close != -1:
                s = s[nl + 1:close].strip()
    start = s.find("{")
    if start < 0:
        return s
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(s)):
        ch = s[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return s[start:]


def validate(text, validator, finish) -> str:
    """The canonical JSON text of a valid answer; StructuredOutputFailed otherwise."""
    def fail(msg):
        return StructuredOutputFailed(msg, raw_output=text, finish_reason=finish)

    def no_duplicates(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"duplicate JSON key: {k}")
            obj[k] = v
        return obj

    def no_constants(name):
        raise ValueError(f"invalid JSON constant: {name}")

    if finish != "stop":
        raise fail(f"structured output was incomplete (finish_reason={finish}); increase the output budget")
    try:
        value = json.loads(_first_object(text), object_pairs_hook=no_duplicates, parse_constant=no_constants,
                           strict=False)
        canonical = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError) as e:
        raise fail(f"model did not return valid JSON: {e}") from e
    try:
        err = next(validator.iter_errors(value), None)
    except Exception as e:  # noqa: BLE001
        raise fail(f"could not validate structured output: {e}") from e
    if err is not None:
        path = "/" + "/".join(str(p) for p in err.absolute_path)
        raise fail(f"model output failed the JSON Schema at {path}: {err.message}")
    return canonical
