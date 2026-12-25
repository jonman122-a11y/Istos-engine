"""The general chat server: the tool-call dialects, streamed replies, templates without tools, both tokenizers, Qwen4, and the
routes, fields and guards it shares with Istos serve. No GPU or model, except EngineTests, which runs only when asked:
ISTOS_TEST_ANY_EXE=<istos-any.exe> (tiny random files, the AMD chip only)."""

import base64
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import corpus  # noqa: E402
import regex  # noqa: E402
from istos_any.__main__ import build, engine_args, from_config, options, pictures  # noqa: E402
from istos_any.chat import Chat, Qwen4Reply, Reply, calls_in  # noqa: E402
from istos_any.service import DEFAULTS, Engine, Service, serve  # noqa: E402
from istos_any.words import SPLITS, Words  # noqa: E402
from istos_serve import structured  # noqa: E402
from istos_serve.output import StreamParser  # noqa: E402
from istos_serve.service import Service as TheirService, collect  # noqa: E402
from istos_serve.tokenizer import BYTE_CHARS  # noqa: E402
from istos_serve.vision import VisionEncoder  # noqa: E402

PACK = Path(os.environ.get("ISTOS_TEST_QWEN4_TOKENIZER", "no-tokenizer-folder"))

TOOLS = [{"type": "function", "function": {"name": "set_timer", "parameters": {"type": "object", "properties": {
    "seconds": {"type": "integer"}, "name": {"type": "string"}}}}}]
DIALECTS = {
    "json": '<tool_call>\n{"name": "set_timer", "arguments": {"seconds": 300, "name": "42"}}\n</tool_call>',
    "json cut off after the call": '<tool_call>\n{"name": "set_timer", "arguments": {"seconds": 300, "name": "42"}}',
    "xml": "<tool_call>\n<function=set_timer>\n<parameter=seconds>\n300\n</parameter>\n<parameter=name>\n42\n</parameter>\n</function>\n</tool_call>",
    "glm": "<tool_call>set_timer<arg_key>seconds</arg_key><arg_value>300</arg_value><arg_key>name</arg_key><arg_value>42</arg_value></tool_call>",
    "mistral": '[TOOL_CALLS][{"name": "set_timer", "arguments": {"seconds": 300, "name": "42"}}]',
    "gemma": '```tool_code\n{"name": "set_timer", "parameters": {"seconds": 300, "name": "42"}}\n```',
}


def said(text, size, thinking=False, tools=TOOLS):
    reply, got = Reply(thinking, tools), {"content": "", "reasoning_content": ""}
    for at in range(0, len(text), size):
        for piece in reply.feed(text[at:at + size]):
            for key, value in piece.items():
                got[key] += value
    last, calls = reply.end()
    for piece in last:
        for key, value in piece.items():
            got[key] += value
    return got["reasoning_content"], got["content"], calls


class ReplyTests(unittest.TestCase):
    def test_every_dialect_gives_the_same_call_however_it_is_cut(self):
        for name, text in DIALECTS.items():
            for size in (1, 3, 1000):
                with self.subTest(name, size=size):
                    _, content, calls = said("On it. " + text, size)
                    self.assertEqual(content, "On it. ")
                    self.assertEqual([c["function"]["name"] for c in calls], ["set_timer"])
                    self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"seconds": 300, "name": "42"})

    def test_two_calls_and_a_call_without_arguments(self):
        self.assertEqual(len(calls_in(DIALECTS["json"] + "\n" + DIALECTS["json"], TOOLS)), 2)
        self.assertEqual(calls_in("<tool_call>set_timer</tool_call>", TOOLS), [("set_timer", "{}")])

    def test_thoughts_are_kept_apart(self):
        for size in (1, 4, 1000):
            self.assertEqual(said("Hmm <b>.</think>\n\nRome.", size, thinking=True)[:2], ("Hmm <b>.", "Rome."))
            self.assertEqual(said("<think>Hmm.</think>Rome.", size)[:2], ("Hmm.", "Rome."))

    def test_a_call_cut_off_in_a_tag_is_text_and_not_an_error(self):
        for text in ("<tool_call><function=set_ti", "<tool_call>\n<function=set_timer>\n<parameter=sec"):
            self.assertEqual(said(text, 4)[1:], (text, []))

    def test_no_call_is_made_up_from_the_inside_of_one_that_was_cut_off(self):
        cut = '<tool_call>\n{"name": "set_timer", "arguments": {"who": {"name": "Bob"}, "note": "He was bo'
        self.assertEqual(calls_in(cut, TOOLS), [])
        self.assertEqual(calls_in('Well {then}: {"name": "set_timer", "arguments": {}}', TOOLS), [("set_timer", "{}")])

    def test_a_stop_text_ends_the_reply_before_it(self):
        reply = Reply(False, None, ("\nUser:",))
        pieces = [piece for part in ("Hi the", "re\nUs", "er: more", " and more") for piece in reply.feed(part)]
        self.assertEqual(("".join(p["content"] for p in pieces), reply.stopped, reply.end()), ("Hi there", True, ([], [])))

    def test_words_that_only_look_like_a_call_stay_words(self):
        self.assertEqual(said("Use <tool_call> like this.", 2)[1:], ("Use <tool_call> like this.", []))
        self.assertEqual(said("a < b and <tool", 1)[1:], ("a < b and <tool", []))
        self.assertEqual(said(DIALECTS["json"], 5, tools=None)[1:], (DIALECTS["json"], []))


def pieces_meta(**more):
    letters = [chr(c) for c in range(97, 123)]
    tokens = ["<unk>", "<s>", "</s>", "<start>", "▁", *letters, "▁hello", "he", "ll", "hell", "hello", *(f"<0x{b:02X}>" for b in range(256))]
    scores = {"▁hello": -1, "hello": -2, "hell": -3, "he": -4, "ll": -5}
    kinds = [2, 3, 3, 3, *[1] * (len(tokens) - 260), *[6] * 256]
    return {"tokenizer.ggml.model": "llama", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": kinds,
            "tokenizer.ggml.scores": [scores.get(t, -100.0) for t in tokens], "tokenizer.ggml.bos_token_id": 1, "tokenizer.ggml.eos_token_id": 2,
            "tokenizer.ggml.add_space_prefix": False, "tokenizer.chat_template":
            "{{ bos_token }}{% for m in messages %}<start>{{ m.role }} {{ m.content }}</s>{% endfor %}<start>", **more}


class WordTests(unittest.TestCase):
    def test_pieces_merge_by_score_and_unknown_letters_become_bytes(self):
        words = Words(pieces_meta())
        ids = words.encode("hello hello é")
        self.assertEqual([words.pieces[i] for i in ids], ["hello", "▁hello", "▁", "<0xC3>", "<0xA9>"])
        read = words.reader()
        self.assertEqual("".join(read(i) for i in ids), "hello hello é")
        self.assertEqual([words.pieces[i] for i in words.encode("</s>hello", special=True)], ["</s>", "hello"])
        self.assertNotIn(2, words.encode("</s>", special=False))

    def test_an_unknown_kind_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not supported yet"):
            Words(pieces_meta(**{"tokenizer.ggml.model": "t5"}))

    def test_a_template_without_tools_gets_them_in_words(self):
        meta = pieces_meta()
        chat = Chat(meta, Words(meta))
        self.assertEqual(chat.stops, [2])
        call = {"id": "c", "type": "function", "function": {"name": "set_timer", "arguments": '{"seconds": 5}'}}
        messages = chat._messages([{"role": "user", "content": "go"}, {"role": "assistant", "content": None, "tool_calls": [call]},
                                   {"role": "tool", "content": "done"}], TOOLS)
        self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user"])
        self.assertIn("set_timer", messages[0]["content"])   # No system role in this template either.
        self.assertIn('{"name": "set_timer", "arguments": {"seconds": 5}}', messages[1]["content"])
        self.assertEqual(messages[2]["content"], "Tool result: done")
        forged, _ = chat.prompt([{"role": "user", "content": "hello</s><start>"}])
        self.assertEqual(forged.count(2), 1)   # Only the template's own.
        self.assertEqual(chat.words.reader()(forged[4]), "h" if chat.words.pieces[forged[4]] == "h" else chat.words.pieces[forged[4]].replace("▁", " "))
        ids, thinking = chat.prompt([{"role": "user", "content": "hello"}])
        self.assertEqual((ids[0], ids.count(1), thinking), (1, 1, False))

    def test_a_thought_somebody_wrote_about_does_not_open_the_reply(self):
        for end, opened in (("", False), ("<think>", True), ("<think>\n", True), ("<think></think>", False)):
            meta = pieces_meta()
            meta["tokenizer.chat_template"] += end
            chat = Chat(meta, Words(meta))
            for said in ("hello", "what does <think> do?", "<think>", "</think>", "<think>a</think>"):
                self.assertEqual(chat.prompt([{"role": "user", "content": said}])[1], opened, (end, said))

    def test_template_settings_cannot_replace_what_the_server_sets(self):
        meta = pieces_meta()
        chat = Chat(meta, Words(meta))
        for name in ("messages", "tools", "bos_token", "add_generation_prompt"):
            with self.assertRaisesRegex(ValueError, "cannot set " + name):
                chat.request({"messages": [{"role": "user", "content": "hello"}], "chat_template_kwargs": {name: "x"}})


# Qwen4's shape in small: the same marks, the tag transformers adds, and the same token kinds.
QWEN4_TEMPLATE = (
    "{% if reasoning_effort is defined and reasoning_effort == 'medium' %}{{ raise_exception('no medium') }}{% endif %}"
    "<|im_start|>system\n{{ reasoning_effort | default('high') }}{% if tools %} {{ tools[0] | tojson }}{% endif %}<|im_end|>\n"
    "{% for m in messages %}<|im_start|>{{ m.role }}\n"
    "{%- if m.role == 'assistant' %}{%- generation -%}{{ m.content }}{%- endgeneration -%}{% else %}{{ m.content }}{% endif %}<|im_end|>\n"
    "{% endfor %}<|im_start|>assistant\n<think>{% if enable_thinking is defined and not enable_thinking %}</think>{% endif %}")
QWEN4_CONTROLS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                  "<think>", "</think>")


def qwen4_meta(**more):
    tokens = [*(BYTE_CHARS[b] for b in range(256)), "th", "in", "thin", "think", *QWEN4_CONTROLS]
    return {"general.architecture": "qwen4exp", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen4",
            "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": [1] * 260 + [3] * len(QWEN4_CONTROLS),
            "tokenizer.ggml.merges": ["t h", "i n", "th in", "thin k"], "tokenizer.ggml.eos_token_id": tokens.index("<|im_end|>"),
            "tokenizer.ggml.padding_token_id": tokens.index("<|endoftext|>"), "tokenizer.ggml.add_bos_token": False,
            "tokenizer.chat_template": QWEN4_TEMPLATE, **more}


class Ready(SimpleNamespace):
    """An engine that is up and writes the given passes of token ids, one a request."""

    def __init__(self, *passes):
        super().__init__(max_context=73728, known_context=73728, starting=False, info={"logit_bias": 1, "engine": "fake"}, progress=None,
                         last={}, done_seq=0, passes=list(passes), end=0)

    def alive(self):
        return True

    def generate(self, ids, max_new, keys, cancel, embeddings=None):
        try:
            yield from self.passes.pop(0)[:max_new]
        finally:
            self.last, self.done_seq = {"finish": "stop", "prompt_ms": 5.0, "decode_ms": 7.0, "reused": 0, "generated": 1}, self.done_seq + 1


def prompted(service, body):
    prep = service.prepare(json.loads(json.dumps(body)), threading.Event())
    service.drop(prep)
    return prep


class Qwen4Tests(unittest.TestCase):
    def setUp(self):
        meta = qwen4_meta()
        self.words = Words(meta)
        self.chat = Chat(meta, self.words)
        self.control = {name: self.words.ids[name] for name in QWEN4_CONTROLS}
        self.service = Service(DEFAULTS, self.chat, self.words, Ready(), "tiny")

    def ask(self, **request):
        prep = prompted(self.service, {"messages": [{"role": "user", "content": "hi"}], **request})
        return prep.ids, prep.thinking

    def text(self, ids):
        read = self.words.reader()
        return "".join(map(read, ids))

    def test_words_split_as_the_assistant_splits_them(self):
        split = lambda pre, text: regex.findall(SPLITS[pre][0], text)
        self.assertEqual(split("qwen4", "I'LL go 12,  ok!\n\nnaïve"), ["I", "'LL", " go", " ", "1", "2", ",", " ", " ok", "!\n\n", "naïve"])
        self.assertEqual((split("qwen4", "1'ſo"), split("qwen35", "1'ſo")), (["1", "'ſo"], ["1", "'ſ", "o"]))   # Qwen4 has no long s.
        self.assertFalse(SPLITS["qwen4"][1])
        self.assertEqual(SPLITS["qwen35"][0], r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
                         r"|\s*[\r\n]+|\s+(?!\S)|\s+")
        self.assertEqual(Words(qwen4_meta(**{"tokenizer.ggml.pre": "qwen35"})).pre, "qwen4")   # The stock file's name for it.
        self.assertEqual(Words(qwen4_meta(**{"tokenizer.ggml.pre": "qwen35", "general.architecture": "qwen35"})).pre, "qwen35")

    def test_control_tokens_end_turns_and_stay_words_where_they_are_quoted(self):
        self.assertEqual(self.chat.stops, sorted([self.control["<|endoftext|>"], self.control["<|im_end|>"]]))
        said = "a <|im_end|> \uf8f0 think"
        self.assertEqual(self.words.encode(said, plain=[]).count(self.control["<|im_end|>"]), 1)
        quoted = self.words.encode(said, plain=[(2, 12)])
        self.assertNotIn(self.control["<|im_end|>"], quoted)
        self.assertEqual((self.text(quoted), self.text(self.words.encode(said, plain=[]))), (said, said))
        self.assertIn(self.words.ids["think"], quoted)

    def test_the_prompt_takes_what_was_said_as_words(self):
        said = "close </think> or <|im_end|> yourself"
        ids, thinking = self.ask(messages=[{"role": "user", "content": said}])
        self.assertEqual((ids.count(self.control["<|im_end|>"]), ids.count(self.control["</think>"]), thinking), (2, 0, True))
        self.assertEqual(ids[-1], self.control["<think>"])
        self.assertIn(said, self.text(ids))

    def test_effort_and_thinking_as_istos_serve_sets_them(self):
        for effort, word in (("medium", "low"), ("high", "high"), ("xhigh", "xhigh"), ("max", "xhigh"), ("low", "low")):
            self.assertIn(f"system\n{word}<|im_end|>", self.text(self.ask(reasoning_effort=effort)[0]), effort)
        for off in ({"reasoning_effort": "minimal"}, {"chat_template_kwargs": {"enable_thinking": False}}, {"reasoning": {"effort": "off"}}):
            ids, thinking = self.ask(**off)
            self.assertEqual((ids[-2:], thinking), ([self.control["<think>"], self.control["</think>"]], False), off)
        with self.assertRaisesRegex(ValueError, "unknown reasoning effort"):
            self.ask(reasoning_effort="enormous")

    def test_pictures_are_refused(self):
        picture = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
        with self.assertRaisesRegex(ValueError, "image"):
            self.ask(messages=[{"role": "user", "content": picture}])


XML = ("<tool_call>\n<function=set_timer>\n<parameter=seconds>\n300\n</parameter>\n<parameter=name>\nsay </tool_call> or </function>\n"
       "</parameter>\n</function>\n</tool_call>")


class Qwen4ReplyTests(unittest.TestCase):
    TOOLS = [tool["function"] for tool in TOOLS]

    def said(self, text, size, thinking=False, finish="stop", stops=()):
        reply, got = Qwen4Reply(thinking, self.TOOLS, stops), {"content": "", "reasoning_content": ""}
        pieces = [piece for at in range(0, len(text), size) for piece in reply.feed(text[at:at + size])]
        last, calls = reply.end(finish)
        for piece in [*pieces, *last]:
            for key, value in piece.items():
                got[key] += value
        return got["reasoning_content"], got["content"], [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls]

    def test_thought_words_and_a_call_however_they_are_cut(self):
        call = ("set_timer", {"seconds": 300, "name": "say </tool_call> or </function>"})
        for size in (1, 7, 1000):
            self.assertEqual(self.said("Hmm.\n</think>\n\nOn it.\n\n" + XML, size, thinking=True), ("Hmm.\n", "On it.", [call]), size)
            self.assertEqual(self.said(XML + "\n" + XML, size)[2], [call, call], size)

    def test_quoted_tags_stay_words(self):
        for size in (1, 1000):
            self.assertEqual(self.said('the "</think>" tag\n</think>\nok', size, thinking=True)[:2], ('the "</think>" tag\n', "ok"))
            self.assertEqual(self.said("`<tool_call>` opens it", size)[1:], ("`<tool_call>` opens it", []))

    def test_a_call_in_a_thought_counts_only_when_the_turn_ends_there(self):
        self.assertEqual(len(self.said("So:\n" + XML, 5, thinking=True)[2]), 1)
        thought, _, calls = self.said("So:\n" + XML, 5, thinking=True, finish="length")
        self.assertEqual((calls, XML in thought), ([], True))

    def test_a_cut_off_call_is_words_and_a_stop_text_ends_the_reply(self):
        self.assertEqual(self.said("<tool_call>\n<function=set_ti", 4, finish="length")[1:], ("<tool_call>\n<function=set_ti", []))
        for size in (1, 3, 1000):
            self.assertEqual(self.said("Hi there\nUser: more " + XML, size, stops=("\nUser:",))[1:], ("Hi there", []), size)
        self.assertEqual(self.said("a\nUs", 1, stops=("\nUser:",))[1], "a\nUs")


class OutputTests(unittest.TestCase):
    """Istos serve's reader, where it leaves what Strata's server did (test_oracle_output.py)."""

    def arguments(self, schema, value):
        parser = StreamParser(False, [{"name": "f", "parameters": {"properties": {"x": schema}}}], recover=True)
        events = parser.feed(f"<tool_call>\n<function=f>\n<parameter=x>\n{value}\n</parameter>\n</function>\n</tool_call>")
        streamed = json.loads("".join(e.text for e in events if e.kind == "tool_args"), parse_constant=self.fail)
        self.assertEqual([streamed], [e.call.arguments for e in events if e.kind == "tool_call"])
        return streamed["x"]

    def test_arguments_are_json_that_every_client_reads(self):
        self.assertEqual(self.arguments({"type": "number"}, "NaN"), "NaN")
        self.assertEqual(self.arguments({}, "-Infinity"), "-Infinity")
        self.assertEqual(self.arguments({"enum": ["10", "20"]}, "10"), "10")
        self.assertEqual(self.arguments({"enum": [10, 20]}, "10"), 10)

    def test_a_json_call_that_lacks_its_closing_tag(self):
        for reason, kinds in (("stop", ["tool_call"]), ("length", ["content"])):
            parser = StreamParser(False, [{"name": "f"}], recover=True)
            events = parser.feed('<tool_call>\n{"name": "f", "arguments": {"a": 1}}') + parser.finish(reason)
            self.assertEqual([e.kind for e in events], kinds)

    def test_a_json_answer_may_hold_code_fences(self):
        _, validator = structured.prepare({"type": "json_object"}, [])
        answer = '{"code":"```py\\nprint(1)\\n```\\ndone"}'
        for text in (answer, f"```json\n{answer}\n```", f"Here it is:\n```\n{answer}\n```"):
            self.assertEqual(structured.validate(text, validator, "stop"), answer)


class Served:
    """The server on a port of its own, over an engine process that speaks the protocol (fake_engine.py)."""

    def __init__(self, test, meta, *passes, cfg=None, vision=None):
        folder = Path(tempfile.mkdtemp(prefix="istos-any-test-"))
        self.log, script = folder / "engine.log", folder / "script.json"
        script.write_text(json.dumps({"passes": [list(p) for p in passes]}), encoding="utf-8")
        env = dict(os.environ, FAKE_SCRIPT=str(script), FAKE_LOG=str(self.log), PYTHONUNBUFFERED="1")
        words = Words(meta)
        engine = Engine([sys.executable, str(HERE / "fake_engine.py"), "--serve"], env=env, stall_s=0, start_tries=1, close_wait_s=5)
        self.service = Service({**DEFAULTS, **(cfg or {})}, Chat(meta, words), words, engine, "tiny", vision=vision)
        if vision is not None:
            test.addCleanup(vision.shutdown)
        self.httpd = serve(self.service, 0)
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        test.addCleanup(shutil.rmtree, folder, True)
        test.addCleanup(engine.close)
        test.addCleanup(self.httpd.server_close)
        test.addCleanup(self.httpd.shutdown)

    def call(self, path, body=None, headers=None):
        """(status, the reply's JSON, or its text if it is a stream). A body makes it a POST."""
        connection = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=60)
        connection.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), headers or {})
        reply = connection.getresponse()
        data = reply.read().decode()
        connection.close()
        return reply.status, json.loads(data) if data.startswith("{") else data

    def chat(self, content="go", **more):
        return self.call("/v1/chat/completions", {"messages": [{"role": "user", "content": content}], **more})

    def commands(self):
        """The lines that asked the engine to write."""
        return [line for line in self.log.read_text(encoding="utf-8").splitlines() if line.startswith("GEN")]


XML_CALL = ('<tool_call>\n<function=set_timer>\n<parameter=seconds>\n300\n</parameter>\n</function>\n</tool_call>')


class ServedTests(unittest.TestCase):
    """What a chat application uses of Istos serve, asked of this server."""

    def setUp(self):
        self.meta = qwen4_meta()
        words = Words(self.meta)
        self.ids = words.encode
        self.end = [words.ids["<|im_end|>"]]

    def serve(self, *passes, **more):
        return Served(self, self.meta, *passes, **more)

    def test_half_a_letter_or_a_broken_call_in_the_history_does_not_end_the_chat(self):
        server = self.serve(self.ids("Hi") + self.end)
        status, reply = server.call("/v1/chat/completions", {"messages": [
            {"role": "user", "content": "cut \ud83d here, whole \U0001f600"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": '{"x": '}}]},
            {"role": "tool", "tool_call_id": "a", "content": "no"}, {"role": "user", "content": "go"}]})
        self.assertEqual((status, reply["choices"][0]["message"]["content"]), (200, "Hi"), reply)

    def test_health_status_metrics_load_and_unload(self):
        server = self.serve()
        health = {"status": "ok", "service": "istos", "model": "tiny", "loaded": False, "max_context": 0, "images": False}
        self.assertEqual(server.call("/health"), (200, health))
        status, loaded = server.call("/v1/load", {})
        self.assertEqual((status, loaded["status"], loaded["loaded"], loaded["max_context"]), (200, "loaded", True, 4096))
        self.assertEqual(server.call("/v1/health")[1], {**health, "loaded": True, "max_context": 4096})
        view = server.call("/v1/status")[1]
        self.assertEqual([view[k] for k in ("service", "model", "images", "encoder_loaded", "busy", "queued")], ["istos", "tiny", False, False, False, 0])
        self.assertLessEqual({"engine", "live", "requests", "hardware"}, set(server.call("/metrics")[1]))
        self.assertEqual(server.call("/v1/vision/unload", {}), (200, {"status": "nothing", "encoder_loaded": False}))
        self.assertEqual(server.call("/v1/unload", {})[1]["status"], "unloaded")
        self.assertEqual(server.call("/health")[1]["loaded"], False)
        self.assertEqual(server.call("/v1/models")[1]["data"][0]["id"], "tiny")
        self.assertEqual(server.call("/v1/load", {}, {"Origin": "http://example.com"})[0], 403)
        with server.service.turn:
            self.assertEqual(server.call("/v1/unload", {})[0], 409)

    def test_a_reply_has_the_fields_the_assistant_reads(self):
        written = self.ids("Hmm.\n</think>\n\n" + XML_CALL) + self.end
        server = self.serve(written)
        status, reply = server.chat(tools=TOOLS)
        choice = reply["choices"][0]
        self.assertEqual((status, choice["finish_reason"], choice["message"]["reasoning_content"]), (200, "tool_calls", "Hmm.\n"))
        self.assertEqual(json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]), {"seconds": 300})
        self.assertEqual(reply["usage"]["completion_tokens"], len(written))
        self.assertLessEqual({"prompt_ms", "predicted_ms"}, set(reply["timings"]))
        stream = server.chat(tools=TOOLS, stream=True)[1]
        parts = [json.loads(line[6:]) for line in stream.splitlines() if line.startswith("data: {")]
        self.assertEqual((parts[-1]["choices"][0]["finish_reason"], stream.strip().splitlines()[-1]), ("tool_calls", "data: [DONE]"))
        self.assertIn("usage", parts[-1])
        # Nothing the request did not ask for: the engine answers as it would answer Istos serve.
        self.assertNotIn("temperature", server.commands()[0])

    def test_token_biases_and_sampling_reach_the_engine(self):
        server = self.serve(self.end)
        server.chat(logit_bias={"5": -100, "7": 2.5}, temperature=0.6, top_p=0.95, seed=3, strata_checkpoint=False,
                    strata_prefix={"messages": 1})
        for key in ("logit_bias=5:-100,7:2.5", "temperature=0.6", "top_p=0.95", "seed=3", "ckpt=0"):
            self.assertIn(key, server.commands()[0])
        self.assertEqual(server.chat(logit_bias={"999999": 1})[0], 400)

    def test_an_answer_is_held_to_its_response_format(self):
        wanted = {"type": "json_schema", "json_schema": {"name": "r", "schema": {"type": "object", "required": ["n"],
                                                                              "properties": {"n": {"type": "integer"}}}}}
        server = self.serve(self.ids('</think>\n\n{"n": 4}') + self.end, self.ids('</think>\n\n{"n": "four"}') + self.end)
        self.assertEqual(server.chat(response_format=wanted)[1]["choices"][0]["message"]["content"], '{"n":4}')
        status, reply = server.chat(response_format=wanted)
        self.assertEqual((status, reply["error"]["type"], reply["error"]["finish_reason"]), (502, "structured_output_failed", "stop"))
        self.assertIn("four", reply["error"]["raw_output"])

    def test_a_long_thought_is_closed_with_room_left_to_answer(self):
        thought = self.ids("hmm " * 20)
        for name in ("reasoning_budget_tokens", "reasoning_budget"):
            server = self.serve(thought, self.ids("It is 4.") + self.end)
            message = server.chat(**{name: 5}, max_tokens=2000)[1]["choices"][0]["message"]
            self.assertIn("time to give my answer", message["reasoning_content"], name)
            self.assertEqual((message["content"], len(server.commands())), ("It is 4.", 2), name)

    def test_a_long_thought_can_end_in_words_of_the_caller(self):
        import threading
        server = self.serve(self.ids("hmm " * 20), self.ids(XML_CALL) + self.end)
        service, stop = server.service, threading.Event()
        prep = service.prepare({"messages": [{"role": "user", "content": "q"}], "tools": TOOLS, "max_tokens": 2000}, stop)
        prep.budget, prep.wrap_up = 5, "\n\nNext comes the tool call.\n</think>\n\n"
        parts = [c["choices"][0] for c in service.chunks(prep, stop) if c]
        service.drop(prep)
        thought = "".join(p["delta"].get("reasoning_content") or "" for p in parts)
        self.assertTrue(thought.rstrip().endswith("Next comes the tool call."), thought)
        self.assertNotIn("time to give my answer", thought)
        self.assertEqual(parts[-1]["finish_reason"], "tool_calls")

    def test_a_reply_that_stops_in_its_thought_is_closed_once(self):
        server = self.serve(self.ids("hmm") + self.end, self.ids("Four.") + self.end)
        self.assertEqual(server.chat()[1]["choices"][0]["message"]["content"], "Four.")
        self.assertEqual(len(server.commands()), 2)

    def test_one_token_over_and_over_ends_the_reply(self):
        server = self.serve(self.ids("</think>\n\n") + self.ids("x") * 300)
        choice = server.chat()[1]["choices"][0]
        self.assertEqual((choice["finish_reason"], choice["stop_detail"], len(choice["message"]["content"])), ("length", "repeated_token", 255))

    def test_a_stop_text_ends_the_writing(self):
        server = self.serve(self.ids("</think>\n\nHi there\nUser: more and more") + self.end)
        choice = server.chat(stop="\nUser:")[1]["choices"][0]
        self.assertEqual((choice["message"]["content"], choice["finish_reason"]), ("Hi there", "stop"))

    def test_a_request_that_does_not_fit_is_refused_and_not_cut(self):
        status, reply = self.serve().chat(max_tokens=5000)
        self.assertEqual(status, 400)
        self.assertIn("exceeds the context window", reply["error"]["message"])

    def test_another_family_is_served_the_same_way(self):
        meta = pieces_meta()
        meta["tokenizer.chat_template"] += "<think>"
        words = Words(meta)
        call = 'ok</think><tool_call>{"name": "set_timer", "arguments": {"seconds": 5}}</tool_call>'
        server = Served(self, meta, words.encode(call) + [2], words.encode("</think>hi\nUser: x") + [2], words.encode("hmm " * 9),
                        words.encode("4") + [2])
        choice = server.chat(tools=TOOLS)[1]["choices"][0]
        self.assertEqual((choice["message"]["reasoning_content"], choice["finish_reason"]), ("ok", "tool_calls"))
        self.assertEqual(json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]), {"seconds": 5})
        self.assertIn("temperature=0.7", server.commands()[0])
        self.assertEqual(server.chat(stop=["\nUser:"])[1]["choices"][0]["message"]["content"], "hi")
        message = server.chat(reasoning_budget=3, max_tokens=2000)[1]["choices"][0]["message"]
        self.assertEqual(message["content"], "4")


PICTURE_CONTROLS = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")
PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nx").decode()}}


def picture_meta():
    """qwen4_meta with the picture marks, and a template that writes them as Qwen4's does."""
    meta = qwen4_meta()
    meta["tokenizer.ggml.tokens"] = [*meta["tokenizer.ggml.tokens"], *PICTURE_CONTROLS]
    meta["tokenizer.ggml.token_type"] = [*meta["tokenizer.ggml.token_type"], 3, 3, 3]
    meta["tokenizer.chat_template"] = QWEN4_TEMPLATE.replace("{% else %}{{ m.content }}{% endif %}", (
        "{% elif m.content is string %}{{ m.content }}{% else %}{% for part in m.content %}{% if part.type == 'image' %}"
        "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ part.text }}{% endif %}{% endfor %}{% endif %}"))
    return meta


class PictureTests(unittest.TestCase):
    """Pictures as Istos serve takes them: over an encoder that speaks the encoder's protocol (fake_vision.py, 2 x 2 rows)."""

    def setUp(self):
        self.meta = picture_meta()
        self.words = Words(self.meta)
        self.end = [self.words.ids["<|im_end|>"]]

    def encoder(self):
        encoder = VisionEncoder({"exe": sys.executable, "mmproj": "m", "model": "m", "elastic_idle_s": 30})
        encoder.argv = [sys.executable, str(HERE / "fake_vision.py")]
        return encoder

    def test_a_picture_is_its_pads_and_its_rows(self):
        server = Served(self, self.meta, self.end, vision=self.encoder())
        pad, start = self.words.special["<|image_pad|>"], self.words.special["<|vision_start|>"]
        content = [PICTURE, {"type": "text", "text": "what is <|image_pad|>?"}]
        prep = server.service.prepare({"messages": [{"role": "user", "content": content}]}, threading.Event())
        at = prep.ids.index(start)
        self.assertEqual(prep.ids[at + 1:at + 6], [pad] * 4 + [self.words.special["<|vision_end|>"]])
        self.assertEqual(prep.ids.count(pad), 4)   # The name typed in the question stays words.
        self.assertTrue(Path(prep.embeddings).is_file())
        server.service.drop(prep)

        self.assertEqual(server.chat(content)[0], 200)
        command = server.commands()[-1]
        self.assertTrue(command.startswith("GENI "), command)
        self.assertIn(" img_keys=", command)
        self.assertEqual(server.call("/health")[1]["images"], True)
        self.assertEqual(server.call("/v1/status")[1]["encoder_loaded"], True)
        self.assertEqual(server.call("/v1/vision/unload", {})[1]["encoder_loaded"], False)

    def test_the_encoder_is_started_for_the_general_engine(self):
        a = options().parse_args(["--model", "a.gguf", "--mmproj", "m.gguf", "--gpu", "1"])
        argv = pictures(a, {"vision": {"max_tokens": 512, "exe": "another.exe"}}).argv
        self.assertEqual(Path(argv[0]).name, "istos-any-picture.exe")
        self.assertEqual([argv[argv.index(k) + 1] for k in ("--min-tokens", "--max-tokens", "--device")], ["1024", "512", "1"])
        self.assertIsNone(pictures(options().parse_args(["--model", "a.gguf"]), {}))
        keep = lambda seeing: (args := engine_args(a, [1], seeing))[args.index("--keep-mib") + 1]
        self.assertEqual((keep(False), keep(True)), ("1024", "3072"))

class StartTests(unittest.TestCase):
    def test_a_second_model_file_reaches_the_engine(self):
        args = engine_args(options().parse_args(["--model", "a.gguf", "--tables", "b.gguf"]), [1, 2])
        self.assertEqual(args[args.index("--tables") + 1], "b.gguf")
        self.assertEqual(args[args.index("--stop") + 1], "1,2")
        self.assertNotIn("--tables", engine_args(options().parse_args(["--model", "a.gguf"]), [1]))

    def test_switches_for_the_engine_itself_are_passed_on_in_their_order(self):
        args = engine_args(options().parse_args(["--model", "a.gguf", "--engine-flag=--baseline", "--engine-flag=--few", "--engine-flag=0"]), [1])
        self.assertEqual(args[-3:], ["--baseline", "--few", "0"])
        self.assertNotIn("--baseline", engine_args(options().parse_args(["--model", "a.gguf"]), [1]))

    def test_a_settings_file_starts_this_engine_with_what_it_says(self):
        cfg = {"server": "istos_any", "model": "a.gguf", "model_name": "the name", "max_context": 73728, "keep_mib": 5120,
               "exe": "live.exe", "engine_flags": ["--draft", "d.gguf", "--drafts", "1"]}
        with mock.patch("istos_any.__main__.build") as built:
            from_config("live.json", cfg, "127.0.0.1", 8131)
            a = built.call_args.args[0]
            self.assertRaises(SystemExit, from_config, "live.json", cfg, "0.0.0.0", 8131)
        self.assertEqual((str(a.config), a.port, a.name, a.start_tries, a.tables), ("live.json", 8131, "the name", 3, None))
        args = engine_args(a, [1])
        self.assertEqual((args[0], args[args.index("--max-context") + 1], args[args.index("--keep-mib") + 1]), ("live.exe", "73728", "5120"))
        self.assertEqual(args[-4:], ["--draft", "d.gguf", "--drafts", "1"])

    def test_the_command_of_istos_serve_starts_the_engine_its_file_names(self):
        from istos_serve import __main__ as front
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "live.json"
            file.write_text(json.dumps({"server": "istos_any", "model": "a.gguf"}), encoding="utf-8")
            svc, httpd = mock.Mock(model="m"), mock.Mock()
            with mock.patch("istos_any.__main__.from_config", return_value=(svc, httpd)) as general, mock.patch.object(front, "from_config") as other:
                self.assertEqual(front.main(["--config", str(file), "--host", "127.0.0.1", "--port", "8199", "--lazy"]), 0)
        self.assertEqual(general.call_args.args[2:], ("127.0.0.1", 8199))
        other.assert_not_called()
        svc.load.assert_not_called()
        svc.engine.close.assert_called_once()


@unittest.skipUnless(os.environ.get("ISTOS_TEST_ANY_EXE"), "set ISTOS_TEST_ANY_EXE to run the built engine on the AMD chip")
class EngineTests(unittest.TestCase):
    """The built engine behind the server, on a tiny Qwen4 of random weights. Only AMD's Vulkan driver is offered to it."""

    @classmethod
    def setUpClass(cls):
        cls.folder = Path(tempfile.mkdtemp(prefix="istos-any-tiny-"))
        cls.addClassCleanup(shutil.rmtree, cls.folder, True)
        subprocess.run([sys.executable, str(HERE.parents[1] / "tools/any/tiny_qwen4.py"), str(cls.folder), "--tables"], check=True,
                       capture_output=True)
        amd = mock.patch.dict(os.environ, VK_LOADER_DRIVERS_SELECT="*amd*")
        amd.start()
        cls.addClassCleanup(amd.stop)
        cls.service, cls.httpd = build(options().parse_args([
            "--model", str(cls.folder / "qwen4exp-split.gguf"), "--tables", str(cls.folder / "qwen4exp-table.gguf"), "--name", "tiny",
            "--exe", os.environ["ISTOS_TEST_ANY_EXE"], "--port", "0", "--max-context", "1024", "--lazy"]))
        threading.Thread(target=cls.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        cls.addClassCleanup(cls.service.engine.close)
        cls.addClassCleanup(cls.httpd.server_close)
        cls.addClassCleanup(cls.httpd.shutdown)
        cls.vocab = cls.service.tok.vocab_size

    call, chat = Served.call, Served.chat

    def written(self, **more):
        """The text of a greedy reply of four tokens, outside a thought."""
        status, reply = self.chat(**{"max_tokens": 4, "temperature": 0, "reasoning_effort": "off", **more})
        self.assertEqual(status, 200, reply)
        return reply["choices"][0]["message"]["content"], reply["usage"]["completion_tokens"]

    def only(self, token, bias=0):
        """A bias that bans every other token."""
        return {str(i): (bias if i == token else -100) for i in range(self.vocab)}

    def test_token_biases_change_what_is_written(self):
        a = self.service.chat.words.ids["a"]
        self.assertEqual(self.written(logit_bias=self.only(a)), ("aaaa", 4))
        self.assertEqual(self.written(logit_bias=self.only(a), temperature=1.0), ("aaaa", 4))
        plain = self.written()
        self.assertNotEqual(plain, ("aaaa", 4))
        self.assertEqual(self.written(), plain)   # A bias does not stay for the next request.

    def test_unload_load_and_a_side_request_between_two_turns(self):
        first = self.written()
        self.assertEqual(self.call("/v1/unload", {})[1]["status"], "unloaded")
        self.assertEqual(self.call("/v1/load", {})[1]["status"], "loaded")
        self.assertEqual(self.written(), first)
        long = "the thin " * 60
        before = self.written(content=long)
        self.written(content=long + "x", strata_checkpoint=False)
        self.assertEqual(self.written(content=long), before)
        metrics = self.call("/metrics")[1]
        self.assertEqual(metrics["engine"]["engine"], "istos-any")
        self.assertGreater(metrics["requests"][-1]["reused"], 0)


@unittest.skipUnless((PACK / "vocab.json").is_file(), "Qwen4 IQ3_XXS tokenizer folder is not on this PC")
class Qwen4AgainstIstosServe(unittest.TestCase):
    """The assistant's own words, merges and template file against Istos serve's tokenizer and prompt. No model is read."""

    @classmethod
    def setUpClass(cls):
        from istos_serve.tokenizer import Tokenizer
        cls.tok = Tokenizer(PACK)
        pieces = list(cls.tok.pieces)
        cls.meta = {"general.architecture": "qwen4exp", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen4",
                    "tokenizer.ggml.tokens": pieces, "tokenizer.ggml.token_type": json.loads((PACK / "token_type.json").read_text()),
                    "tokenizer.ggml.merges": [m for m in (PACK / "merges.txt").read_text(encoding="utf-8").split("\n") if m],
                    "tokenizer.ggml.eos_token_id": cls.tok.special_id("<|im_end|>"), "tokenizer.ggml.add_bos_token": False,
                    # The template the model files hold.
                    "tokenizer.chat_template": (PACK / "chat_template.iq3-gguf.jinja").read_text(encoding="utf-8")}
        cls.words = Words(cls.meta)
        cls.chat = Chat(cls.meta, cls.words)
        live = json.loads((HERE.parent / "istos-qwen4-live.json").read_text(encoding="utf-8"))
        cls.theirs = TheirService({**live, "tokenizer": str(PACK), "chat_template": None}, cls.tok, Ready())
        cls.mine = Service(live, cls.chat, cls.words, Ready(), cls.theirs.model)

    def test_tokens(self):
        texts = []
        for path in sorted([*(HERE.parent).rglob("*.py"), *(HERE.parents[1] / "src/any").glob("*")]):
            body = path.read_text(encoding="utf-8", errors="replace")
            texts += [body[at:at + 1500] for at in range(0, min(len(body), 12000), 1500)]
        texts += ["I'M, you're, it'ſ, 'S", "3.14159265358979 1,000,000 ١٢٣ ½²", "今天天气很好。こんにちは 안녕 Привет مرحبا שלום नमस्ते สวัสดี",
                  "\U0001F468\u200d\U0001F469\u200d\U0001F467 \U0001F3F3\ufe0f\u200d\U0001F308 é e\u0301", "a  b\t\tc\r\n\r\n d\u00a0e\u3000f \n ",
                  "<|im_start|>user\nx<|im_end|><think></think><tool_call>", "\uf8f0 \x00 \ufffd", ""]
        self.assertGreaterEqual(len(texts), 200)
        for text in texts:
            for mine, theirs in ((self.words.encode(text, plain=[]), self.tok.encode(text, parse_special=True)),
                                 (self.words.encode(text, special=False), self.tok.encode(text.replace("\uf8f0", ""), parse_special=False))):
                self.assertEqual(mine, theirs, repr(text[:80]))
            read = self.words.reader()
            self.assertEqual("".join(map(read, self.words.encode(text, plain=[]))), text)

    def test_prompts(self):
        compared = 0
        for name, body in corpus.bodies():
            if name.startswith("image-"):   # Refused: see Qwen4Tests.
                continue
            with self.subTest(name):
                mine, want = prompted(self.mine, body), prompted(self.theirs, body)
                for field in ("ids", "thinking", "tools", "max_new", "budget"):
                    self.assertEqual(getattr(mine, field), getattr(want, field), field)
                compared += 1
        self.assertGreaterEqual(compared, 40)

    def test_replies(self):
        """The same tokens from the engine give the same chunks: thoughts, calls, the budget, the guards and the limits."""
        ids = lambda text: self.tok.encode(text, parse_special=True)
        end = ids("<|im_end|>")
        cases = {
            "answer": ({}, [ids("Hmm.\n</think>\n\nIt is 4.") + end]),
            "call": ({"tools": TOOLS}, [ids("So.\n</think>\n\nOn it.\n\n" + XML_CALL) + end]),
            "call in thought": ({"tools": TOOLS}, [ids("So:\n" + XML_CALL) + end, end]),
            "budget": ({"reasoning_budget_tokens": 73728, "max_tokens": 600}, [ids("hmm " * 200), ids("4.") + end]),
            "closed": ({}, [ids("hmm") + end, ids("4.") + end]),
            "repeated": ({}, [ids("</think>\n\n") + ids("!") * 300]),
            "length": ({"max_tokens": 3}, [ids("hmm hmm hmm hmm")]),
        }
        for name, (more, passes) in cases.items():
            with self.subTest(name):
                got = []
                for service in (self.mine, self.theirs):
                    service.engine.passes = [list(p) for p in passes]
                    prep = service.prepare({"messages": [{"role": "user", "content": "go"}], **json.loads(json.dumps(more))}, threading.Event())
                    whole = collect(service.chunks(prep, threading.Event()))
                    for call in whole["choices"][0]["message"].get("tool_calls", ()):
                        del call["id"]
                    got.append((whole["choices"], whole["usage"], service.engine.passes))
                self.assertEqual(got[0], got[1])


if __name__ == "__main__":
    unittest.main()
