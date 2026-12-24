"""Istos serve's request layer and HTTP surface over the general engine: the same routes, fields, limits, guards and errors,
with the words and the chat template of the model file. ../SERVING.md says which fields it reads."""

from __future__ import annotations

import threading
from types import SimpleNamespace

from istos_serve import server, service
from istos_serve.engine import EngineProcess
from istos_serve.output import Event, ToolCall
from istos_serve.prompt import IMAGE_PAD, VISION_START, PromptBuilder, history_arguments
from jinja2.exceptions import SecurityError, TemplateError

from .chat import Qwen4Reply

# The server's usual behaviour. A --config file of the same keys replaces them.
DEFAULTS = {"reasoning_close_retry": True, "tool_call_recovery": True, "reasoning_effort_map": {"medium": "low", "high": "high"},
            "engine_stall_s": 0}


class Engine(EngineProcess):
    """Ends a reply at a stop text: Istos serve's loop knows only stop tokens, so it is handed one."""
    reader, end = None, 0

    def generate(self, *args, **kwargs):
        written = super().generate(*args, **kwargs)
        try:
            for token in written:
                yield token
                if self.reader is not None and self.reader.stopped:
                    yield self.end
                    return
        finally:
            written.close()


def _events(pieces):
    return [Event("reasoning" if "reasoning_content" in piece else "content", *piece.values()) for piece in pieces]


class _Parser:
    """A Reply as Istos serve's loop sees its parser: pieces as events, the calls at the end."""
    buf, pending = "", ()

    def __init__(self, reply):
        self.reply = reply

    @property
    def state(self):
        return "reasoning" if self.reply.thinking else "content"

    def feed(self, text):
        return _events(self.reply.feed(text))

    def finish(self, reason):
        last, calls = self.reply.end(reason)
        return _events(last) + [Event("tool_call", call=ToolCall(c["function"]["name"], history_arguments(c["function"]["arguments"]), c["id"]))
                                for c in calls]


class Service(service.Service):
    def __init__(self, cfg: dict, chat, words, engine, name: str, vision=None):
        tok = SimpleNamespace(vocab_size=len(words.pieces), token_bytes=words.raw,
                              encode=lambda text, parse_special=False: words.encode(text, special=parse_special),
                              decode=lambda ids: b"".join(map(words.raw, ids)).decode("utf-8", "replace"))
        # Istos serve reads a template and a tokenizer folder here. Both come from the model file instead.
        real = service.ChatTemplate, service.PromptBuilder
        service.ChatTemplate = service.PromptBuilder = lambda *_: None
        try:
            super().__init__(cfg, tok, engine, vision=vision, model_name=name)
        finally:
            service.ChatTemplate, service.PromptBuilder = real
        self.chat, self._now = chat, threading.local()
        self.builder = SimpleNamespace(encode=self._ids)
        if vision is not None:   # Qwen4's pictures: Istos serve repeats the pad of each by its own steps.
            pad, start = words.special[IMAGE_PAD], words.special[VISION_START]
            builder = SimpleNamespace(tok=tok, pad=pad, vision_start=start)
            self.builder.expand_images = lambda ids, counts: PromptBuilder.expand_images(builder, ids, counts)
        self.stop_ids, engine.end = set(chat.stops), chat.stops[0]

    def _ids(self, messages, tools, settings):
        # Qwen4 is prompted from what Istos serve made of the request; other families from the request itself.
        return self.chat.encode(messages, tools, settings) if self.chat.qwen4 else self._now.ids

    def prepare(self, req, cancel):
        req = dict(req)
        if "reasoning_budget" in req:   # This server's older name for it.
            req.setdefault("reasoning_budget_tokens", req["reasoning_budget"])
        stops = req.get("stop") or ()
        stops = [s for s in ([stops] if isinstance(stops, str) else stops) if isinstance(s, str) and s]
        reply = None
        if not self.chat.qwen4:
            req = {"temperature": 0.7, "top_p": 0.95, "top_k": 40, **req}   # Unasked, a general model should not answer greedily.
            try:
                self._now.ids, reply = self.chat.request(req, stops)
            except (TemplateError, SecurityError) as error:
                raise ValueError(str(error)) from None
        prep = super().prepare(req, cancel)
        if reply is not None:
            prep.thinking = reply.thinking
        elif stops:
            reply = Qwen4Reply(prep.thinking, prep.tools, stops)
        prep.extra["reply"] = reply
        return prep

    def _generate(self, prep, cancel):
        reply = prep.extra.get("reply")
        if reply is None:   # Qwen4 is read by Istos serve's own parser.
            yield from super()._generate(prep, cancel)
            return
        self.engine.reader = reply
        written = None
        try:
            # Istos serve makes its parser by name before the first thing it yields: for that moment the name is this reply's.
            real, service.StreamParser = service.StreamParser, lambda **_: _Parser(reply)
            try:
                written = super()._generate(prep, cancel)
                first = next(written)
            finally:
                service.StreamParser = real
            yield first
            yield from written
        finally:
            self.engine.reader = None
            if written is not None:
                written.close()


def serve(svc: Service, port: int):
    """Istos serve's HTTP surface on this PC only, closed to web pages, with the list of models."""

    class Handler(server.make_handler(svc)):
        def do_GET(self):
            if self.path == "/v1/models":
                return self._json(200, {"object": "list", "data": [{"id": svc.model, "object": "model"}]})
            if self.path == "/v1/health":
                self.path = "/health"
            return super().do_GET()

        def do_POST(self):
            if self.headers.get("Origin"):   # No web page may use this server.
                self.close_connection = True
                return self._error(403, "refused", "refused")
            return super().do_POST()

    return server.Server(("127.0.0.1", port), Handler)
