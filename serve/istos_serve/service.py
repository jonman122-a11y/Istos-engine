"""The request layer: one engine, one request at a time, OpenAI chat completions in and out.

Request -> prompt ids (prompt.py) -> engine GEN/GENI (engine.py) -> token ids -> text (tokenizer.StreamDecoder) ->
events (output.StreamParser) -> OpenAI chunks. Around the generation:

* the thinking budget (reasoning_budget_tokens, capped to leave an answer reserve): at a clean point the reply is
  stopped and re-issued with prompt + generated tokens + a short wrap-up that closes the thinking;
* the close retry (config reasoning_close_retry): a reply that stops inside its thinking with no answer gets
  `</think>` and continues once;
* the repeat guard (repeat_stop_tokens, default 256 of one token in a row) and the optional reasoning-loop guard
  (config reasoning_loop_recovery "stop" | "recover"), both ending as "length" with a stop_detail.
"""
from __future__ import annotations

import collections
import json
import logging
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import structured
from .engine import EngineDied, EngineNonFinite, EngineStarting, EngineStuck
from .output import THINK_CLOSE, Event, StreamParser
from .prompt import (IMAGE_PAD, ChatTemplate, PromptBuilder, PromptError, apply_effort_map, chat_request, effort_map,
                     image_sources)
from .tokenizer import StreamDecoder
from .vision import VisionDown

LOG = logging.getLogger("istos_serve")

CTX_SLACK = 8
ANSWER_RESERVE_MIN = 512
REPEAT_STOP_TOKENS = 256
REASONING_CLOSE = "\n</think>\n\n"
REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
XHIGH_SENTENCE = ("Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
                  "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity "
                  "in the final answer.")
LOW_SENTENCE = ("Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
                "conclusion without unnecessary elaboration.")
LOOP_CHECK_EVERY = 512
LOOP_COVERAGE = 0.25
QUEUE_BEAT_S = 10.0
KEEPALIVE_S = 10.0
QUEUE_POLL_S = 0.25


class ModelBusy(RuntimeError):
    """HTTP 409."""


class ClientGone(Exception):
    pass


# ------------------------------------------------------------------------------------------------ the turn
class Turn:
    """A first-come first-served lock with places in line that can be given up."""

    def __init__(self):
        self._cv = threading.Condition()
        self._held = False
        self._line: collections.deque = collections.deque()

    def enter(self) -> "_Place":
        with self._cv:
            place = _Place(self)
            self._line.append(place)
            self._grant()
            return place

    def _grant(self):
        if not self._held and self._line:
            place = self._line.popleft()
            place.granted = True
            self._held = True
            self._cv.notify_all()

    def try_acquire(self) -> bool:
        with self._cv:
            if self._held or self._line:
                return False
            self._held = True
            return True

    def acquire(self) -> None:
        place = self.enter()
        try:
            place.wait(None)
        except BaseException:   # interrupted while waiting: give the place up (and the turn, if it came meanwhile)
            if place.leave():
                self.release()
            raise

    def release(self) -> None:
        with self._cv:
            self._held = False
            self._grant()

    def busy(self) -> bool:
        with self._cv:
            return self._held or bool(self._line)

    def waiting(self) -> int:
        with self._cv:
            return len(self._line)

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


class _Place:
    def __init__(self, turn: Turn):
        self.turn, self.granted = turn, False

    def wait(self, timeout: float | None) -> bool:
        with self.turn._cv:
            if not self.granted:
                self.turn._cv.wait_for(lambda: self.granted, timeout)
            return self.granted

    def leave(self) -> bool:
        """Give the place up. True when the turn had been granted meanwhile (the caller must release it)."""
        with self.turn._cv:
            if self.granted:
                return True
            try:
                self.turn._line.remove(self)
            except ValueError:
                pass
            return False


# ------------------------------------------------------------------------------------------------ helpers
def check_sampling(req: dict) -> None:
    """Sampling fields of the wrong JSON type are a 400 (numbers sent as strings are read)."""
    if req.get("repeat_penalty") is not None and req.get("repetition_penalty") is None:
        req["repetition_penalty"] = req["repeat_penalty"]
    rl = req.get("repeat_last_n")
    if req.get("penalty_last_n") is None and isinstance(rl, int) and not isinstance(rl, bool) and rl > 0:
        req["penalty_last_n"] = rl
    for key, integer in (("temperature", False), ("top_p", False), ("min_p", False), ("presence_penalty", False),
                         ("frequency_penalty", False), ("repetition_penalty", False), ("top_k", True),
                         ("penalty_last_n", True), ("seed", True)):
        value = req.get(key)
        if value is None:
            continue
        want = "an integer" if integer else "a number"
        if isinstance(value, str) and value.strip():
            try:
                num = float(value)
                if integer:
                    if num != int(num):
                        raise ValueError
                    num = int(num)
                elif re.fullmatch(r"\s*[+-]?\d+\s*", value):
                    num = int(value)
            except (ValueError, OverflowError):
                raise ValueError(f"{key}: {want}") from None
            if num != num or num in (math.inf, -math.inf):
                raise ValueError(f"{key}: {want}")
            req[key] = value = num
        if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
            raise ValueError(f"{key}: {want}")


def normalize_bias(value, vocab_size=None) -> dict[int, float]:
    if value is None:
        return {}
    if isinstance(value, dict):
        entries, pairs = list(value.items()), False
    elif isinstance(value, list):
        entries, pairs = value, True
    else:
        raise ValueError("logit_bias: expected an object or a list of [token_id, bias] pairs")
    out: dict[int, float] = {}
    for entry in entries:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError("logit_bias: each entry must be [token_id, bias]")
        token, bias = entry
        if isinstance(token, bool) or not isinstance(token, (str, int)) or not re.fullmatch(r"[0-9]+", str(token)):
            raise ValueError("logit_bias: token IDs must be non-negative integers")
        token = int(token)
        if token > 2147483647 or (vocab_size is not None and token >= vocab_size):
            raise ValueError("logit_bias: token ID outside the model vocabulary")
        if token in out:
            raise ValueError("logit_bias: duplicate token ID")
        if pairs and bias is False:
            bias = -100.0
        if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not math.isfinite(bias) \
                or not -100 <= bias <= 100:
            raise ValueError("logit_bias: biases must be finite numbers between -100 and 100; false is a pair-list ban")
        out[token] = float(bias)
    if vocab_size is not None and out and sum(b == -100 for b in out.values()) == vocab_size:
        raise ValueError("logit_bias: cannot ban the entire vocabulary")
    return out


def engine_keys(s: dict) -> str:
    """The GEN key=value fields for a request's sampling settings (engine defaults when absent)."""
    out = []
    t = s.get("temperature")
    if isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) > 0.0:
        out.append(f"temperature={float(t)!r}")
    tp = s.get("top_p")
    if isinstance(tp, (int, float)) and not isinstance(tp, bool) and float(tp) < 1.0:
        out.append(f"top_p={float(tp)!r}")
    tk = s.get("top_k")
    if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
        out.append(f"top_k={tk if 1 <= tk <= 64 else 64}")
    mp = s.get("min_p")
    if isinstance(mp, (int, float)) and not isinstance(mp, bool) and 0.0 < float(mp) <= 1.0:
        out.append(f"min_p={float(mp)!r}")
    penalties = []
    for field_name, key, neutral in (("repetition_penalty", "penalty_repeat", 1.0),
                                     ("frequency_penalty", "penalty_freq", 0.0),
                                     ("presence_penalty", "penalty_present", 0.0)):
        v = s.get(field_name)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) != neutral:
            penalties.append(f"{key}={float(v)!r}")
    if penalties:
        out += penalties
        n = s.get("penalty_last_n")
        out.append(f"penalty_last_n={n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else 64}")
    seed = s.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
        out.append(f"seed={seed}")
    tune = s.get("strata_tune")
    if isinstance(tune, dict):
        for k in ("pcie_frac", "spec_min_p"):
            v = tune.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                out.append(f"{k}={float(v)!r}")
        ac = tune.get("aux_cpus")
        if isinstance(ac, bool) or (isinstance(ac, (int, float)) and ac in (0, 1)):
            out.append(f"aux_cpus={int(ac)}")
    if s.get("strata_checkpoint") is False:
        out.append("ckpt=0")
    keys = s.get("img_keys")
    if keys:
        out.append("img_keys=" + ",".join(keys))
    proj = s.get("experimental_speed_projection")
    if isinstance(proj, bool):
        out.append(f"cvec={int(proj)}")
    bias = normalize_bias(s.get("logit_bias"))
    if bias:
        out.append("logit_bias=" + ",".join(f"{i}:{b:g}" for i, b in sorted(bias.items())))
    return "".join(" " + k for k in out)


def repeat_coverage(text: str) -> float:
    """Share of the last 2,000 words covered by 12-word passages seen at least three times in the last 30,000
    (1.0 when the last 2,048 characters repeat with a period of at most 64)."""
    tail = text[-2048:].lower()
    if len(tail) == 2048:
        for p in range(1, 65):
            if tail[p:] == tail[:-p]:
                return 1.0
    words = re.findall(r"\w+|[^\w\s]", text.lower())[-30000:]
    width, window = 12, 2000
    if len(words) < window:
        return 0.0
    grams = [tuple(words[i:i + width]) for i in range(len(words) - width + 1)]
    seen = collections.Counter(grams)
    start = len(words) - window
    covered = set()
    for i in range(start, len(grams)):
        if seen[grams[i]] >= 3:
            covered.update(range(i, i + width))
    return len(covered) / (len(words) - start)


def timings_of(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    if last.get("prompt_read") is not None and last.get("finish") != "cancel":
        cache_n = max(cache_n, max(0, prompt_tokens - int(last["prompt_read"])))
    prompt_n = max(0, prompt_tokens - cache_n)
    prompt_ms, decode_ms = float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    decoded = int(last.get("generated") or generated)
    t = {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
         "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
         "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
         "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
         "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
         "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None}
    if last.get("drafts_offered") is not None:
        t["draft_n"] = int(last["drafts_offered"])
        t["draft_n_accepted"] = int(last["drafts_accepted"])
    return t


def request_record(now: float, started: float | None, finish: str, seen: int, n: int, last: dict,
                   timings: dict | None) -> dict:
    """One finished request for GET /metrics: counts and timings only. The prompt_read / decode_tok_s /
    duration_s / hit_rate / file_mb names are the ones a slow-request monitor reads."""
    rec = {"time": now, "finish": finish, "prompt_tokens": seen, "output_tokens": n, "reused": last.get("reused"),
           "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms")}
    if started:
        rec["duration_s"] = round(max(0.0, now - started), 2)
    if timings:
        rec["prompt_read"] = timings.get("prompt_n")
        rec["decode_tok_s"] = timings.get("predicted_per_second")
    if last.get("lookups"):
        rec["hit_rate"] = round(int(last.get("hits") or 0) / int(last["lookups"]), 4)
    if last.get("file_mb") is not None:
        rec["file_mb"] = round(float(last["file_mb"]), 1)
    return rec


def merge_segments(segments: list[dict]) -> dict:
    """One request's engine figures over its passes: the first pass's prompt accounting, the others summed."""
    if not segments:
        return {}
    out = dict(segments[-1])
    for k in ("reused", "prompt_read"):
        if k in segments[0]:
            out[k] = segments[0][k]
        else:
            out.pop(k, None)
    for k in ("prompt_ms", "decode_ms", "generated", "drafts_offered", "drafts_accepted", "hits", "lookups",
              "offloaded", "ram_blobs", "file_blobs", "file_mb"):
        if any(s.get(k) is not None for s in segments):
            out[k] = sum(s.get(k) or 0 for s in segments)
    return out


# How one engine pass (a segment) of a request ended (each segment gets an explicit outcome, and
# the loop's retry decisions are one pure function of it):
SEGMENT_ENDS = (
    "ended",          # the engine's generator finished (its own stop, the token limit or a cancel)
    "stop",           # a stop token
    "repeat",         # the repeated-token guard
    "loop_stop",      # the reasoning-loop guard in "stop" mode
    "loop_recover",   # the reasoning-loop guard in "recover" mode, with a low-effort prompt ready
    "wrap",           # the thinking budget ran out at a clean point
    "nonfinite",      # the engine reported non-finite logits
)


def next_step(end: str, *, cancelled: bool, generated: int, max_new: int, nonfinite_retried: bool,
              close_wanted: bool, close_room: bool, wrap_room: bool) -> str:
    """What the generation loop does after a segment that ended with `end`. `generated` is the request's output so
    far; `close_wanted` is the close retry's own condition (a thinking reply that stopped inside its thinking with no
    answer, not yet retried); `close_room` and `wrap_room` say whether REASONING_CLOSE or REASONING_WRAP_UP still
    fits in `max_new`. Returns one of:
      "retry"          non-finite before any output, the first time: the same prompt once more
      "fail"           non-finite before any output again: the request fails
      "end_nonfinite"  non-finite after some output: finish as "length" (stop_detail non_finite)
      "recover"        the loop guard's low-effort prompt, with hotter sampling
      "close"          append REASONING_CLOSE and continue
      "wrap"           append REASONING_WRAP_UP and continue
      "end"            finish with what there is
    """
    if end not in SEGMENT_ENDS:
        raise ValueError(f"unknown segment end {end!r}")
    if end == "nonfinite" and not cancelled:
        if generated == 0:
            return "fail" if nonfinite_retried else "retry"
        return "end_nonfinite"
    if end == "loop_recover" and not cancelled and generated < max_new:
        return "recover"
    if close_wanted and not cancelled and close_room:
        return "close"
    if end != "wrap" or cancelled:
        return "end"
    return "wrap" if wrap_room else "end"


@dataclass
class Prepared:
    ids: list[int]
    thinking: bool
    tools: list[dict] | None
    max_new: int
    sampling: dict
    budget: int | None
    validator: object = None
    embeddings: str | None = None
    img_keys: list[str] | None = None
    model: str = ""
    extra: dict = field(default_factory=dict)
    wrap_up: str = REASONING_WRAP_UP   # what ends a thought that reached its budget


# ------------------------------------------------------------------------------------------------ one reply
class _Reply:
    """A reply while it is written. The engine writes it in one or more passes (segments): next_step() says after each
    whether another follows, and what that one reads. Every generator here yields ("ping", None) or ("event", Event)."""

    def __init__(self, svc: "Service", prep: Prepared, cancel: threading.Event):
        self.svc, self.prep, self.cancel = svc, prep, cancel
        self.embeddings = prep.embeddings
        self.sampling = prep.sampling
        self.budget = self._thinking_budget()
        self.parser = svc._parser(prep)
        self.detok = StreamDecoder(svc.tok)
        self.prompt = prep.ids          # what the next pass reads
        self.written: list[int] = []    # every token of the reply, the ones added here included
        self.segments: list[dict] = []  # the engine's record of each pass
        self.finish, self.stop_detail = "length", "max_tokens"
        self.same, self.run = None, 0   # the last token, and how often it came in a row
        self.answered = False           # an answer or a tool call has begun
        self.thought = 0                # tokens of thinking so far
        self.reasoning = ""             # its text, for the loop guard
        self.next_check = LOOP_CHECK_EVERY
        self.recover_prompt = None      # set when the loop guard asks for a pass at low effort
        self.recovered = self.closed = self.nonfinite_retried = False   # each happens once at most

    def _thinking_budget(self) -> int | None:
        budget, max_new = self.prep.budget if self.prep.thinking else None, self.prep.max_new
        if not budget or max_new <= 0:
            return budget
        reserve = min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
        return max(1, min(budget, max_new - reserve))

    def write(self):
        max_new = self.prep.max_new
        close, wrap = (self.svc.tok.encode(text, parse_special=True) for text in (REASONING_CLOSE, self.prep.wrap_up))
        while True:
            before = len(self.segments)
            end, tokens = yield from self._pass()
            room = max_new - len(self.written)
            step = next_step(end, cancelled=self.cancel.is_set(), generated=len(self.written), max_new=max_new,
                             nonfinite_retried=self.nonfinite_retried, close_wanted=self._stopped_in_thought(end),
                             close_room=room > len(close), wrap_room=room > len(wrap))
            if step == "retry":
                self.nonfinite_retried = True
                del self.segments[before:]
            elif step == "fail":
                raise EngineNonFinite("the model's output became non-finite twice in a row; send the request again")
            elif step == "recover":
                self.recovered = True
                self.sampling = {**self.sampling,
                                 "temperature": max(1.0, float(self.sampling.get("temperature") or 0)),
                                 "presence_penalty": max(1.5, float(self.sampling.get("presence_penalty") or 0))}
                self.prompt = self.recover_prompt
            elif step == "close":
                self.closed, self.finish = True, "length"
                yield from self._add(close)
                self.prompt = self.prompt + tokens + close
            elif step == "wrap":
                self.budget = None
                yield from self._add(wrap)
                self.prompt = self.prompt + tokens + wrap
            else:
                if step == "end_nonfinite":
                    self.finish, self.stop_detail = "length", "non_finite"
                return

    def _add(self, tokens: list[int]):
        """Tokens that the server writes into the reply itself."""
        for t in tokens:
            self.written.append(t)
            for ev in self.parser.feed(self.detok.push(t)):
                yield "event", ev

    def _pass(self):
        """One pass of the engine. Returns how it ended (SEGMENT_ENDS) and its tokens, without a stop token."""
        engine = self.svc.engine
        records = engine.done_seq
        gen = engine.generate(self.prompt, self.prep.max_new - len(self.written), engine_keys(self.sampling), self.cancel,
                              embeddings=self.embeddings)
        tokens: list[int] = []
        leaving = False
        try:
            end = yield from self._read(gen, tokens)
        except EngineNonFinite:
            end = "nonfinite"
        except GeneratorExit:
            leaving = True
            raise
        finally:
            try:
                gen.close()
            except EngineDied:
                if not leaving and not self.cancel.is_set():
                    raise
            # this pass's DONE record, if the engine sent one (a refusal or a lost engine sends none)
            if engine.done_seq != records and engine.last:
                self.segments.append(dict(engine.last))
        return end, tokens

    def _read(self, gen, tokens: list[int]):
        """Read a pass token by token until something ends it. Returns what did."""
        svc = self.svc
        quiet_since = time.perf_counter()
        for t in gen:
            if t is None:
                quiet_since = time.perf_counter()
                yield "ping", None
                continue
            self.written.append(t)
            if t in svc.stop_ids:
                self.finish = "stop"
                return "stop"
            tokens.append(t)
            self.run = self.run + 1 if t == self.same else 1
            self.same = t
            if svc.repeat_stop and self.run >= svc.repeat_stop:
                self.stop_detail = "repeated_token"
                return "repeat"
            events = self.parser.feed(self.detok.push(t))
            with svc.status_lock:
                svc.status["generated"] = len(self.written)
            for ev in events:
                if svc.loop_guard and ev.kind == "reasoning":
                    self.reasoning += ev.text or ""
                if ev.kind in ("content", "tool_start", "tool_call"):
                    self.answered = True
                yield "event", ev
            if events:
                quiet_since = time.perf_counter()
            elif time.perf_counter() - quiet_since >= KEEPALIVE_S:
                quiet_since = time.perf_counter()
                yield "ping", None
            if self.parser.state == "reasoning":
                end = self._loop_guard() or self._over_budget()
                if end:
                    return end
        return "ended"

    def _loop_guard(self) -> str | None:
        """Every LOOP_CHECK_EVERY tokens, at a clean point: does the thinking go round in circles?"""
        svc, parser = self.svc, self.parser
        if (not svc.loop_guard or self.recovered or len(self.written) < self.next_check
                or parser.buf or parser.pending or self.detok.pending()):
            return None
        self.next_check = len(self.written) + LOOP_CHECK_EVERY
        if repeat_coverage(self.reasoning) < LOOP_COVERAGE:
            return None
        if svc.loop_guard == "stop":
            self.stop_detail = "reasoning_loop"
            return "loop_stop"
        if not self.embeddings:
            self.recover_prompt = svc._low_effort_prompt(self.prep.ids, self.written)
        return "loop_recover" if self.recover_prompt is not None else None

    def _over_budget(self) -> str | None:
        """Has the thinking used up its budget? Said only at a clean point, so that no word is cut."""
        if not self.budget:
            return None
        self.thought += 1
        clean = not self.parser.buf and not self.detok.pending()
        return "wrap" if self.thought >= self.budget and clean else None

    def _stopped_in_thought(self, end: str) -> bool:
        """The model ended its reply inside its thinking, without an answer: worth closing the thinking once."""
        return (self.svc.close_retry and self.prep.thinking and self.finish == "stop" and not self.closed
                and not self.answered and end != "wrap" and self.parser.state == "reasoning"
                and self.parser.buf != THINK_CLOSE and not self.cancel.is_set())


# ------------------------------------------------------------------------------------------------ service
class Service:
    def __init__(self, cfg: dict, tokenizer, engine, vision=None, model_name: str | None = None):
        self.cfg = cfg
        self.tok = tokenizer
        self.builder = self._prompts()
        self.engine = engine
        self.vision = vision
        self.model = model_name or cfg.get("model_name") or "istos"
        self.turn = Turn()
        self.status_lock = threading.Lock()
        self.status = {"busy": False}   # "queued" is the turn's line (queued()), not a separate count
        self.close_retry = cfg.get("reasoning_close_retry") is True
        self.recover_calls = cfg.get("tool_call_recovery") is True
        self.effort_map = effort_map(cfg.get("reasoning_effort_map"))   # e.g. Qwen4: {"medium": "low"}
        rs = cfg.get("repeat_stop_tokens", REPEAT_STOP_TOKENS)
        self.repeat_stop = int(rs) if isinstance(rs, int) and not isinstance(rs, bool) and rs > 0 else 0
        loop = cfg.get("reasoning_loop_recovery", False)
        self.loop_guard = "recover" if loop is True else loop if loop in ("stop", "recover") else False
        self.default_budget = cfg.get("reasoning_budget_tokens") or 0
        self.stop_ids = set(tokenizer.encode("<|im_end|>", parse_special=True)
                            + tokenizer.encode("<|endoftext|>", parse_special=True))
        self.started_at = time.time()
        self.history = collections.deque(maxlen=200)
        self.totals = {"requests": 0, "prompt_tokens": 0, "output_tokens": 0, "reused": 0}
        self.last_request_at = None

    def _prompts(self) -> PromptBuilder:
        """What makes the token ids of a request. The general engine has its own."""
        path = self.cfg.get("chat_template") or Path(self.cfg.get("tokenizer") or ".") / "chat_template.jinja"
        self.template = ChatTemplate(path)   # the desktop app reads it
        return PromptBuilder(self.tok, self.template)

    # ---------------------------------------------------------------- lifecycle
    def loaded(self) -> bool:
        return self.engine.alive()

    def context(self) -> int:
        return int(self.engine.max_context or self.engine.known_context or 0)

    def ensure_loaded(self) -> None:
        """Start the engine if it is not running (the caller holds the turn)."""
        if not self.engine.alive():
            self.engine.start()

    def queued(self) -> int:
        """Everything waiting for the turn: requests, cold starts and picture encodes (one
        definition of waiting, read from the turn itself, so a failed start cannot leave a count behind)."""
        return self.turn.waiting()

    def load(self) -> None:
        """Before a request: make sure the engine runs (waits for the turn when it must start it)."""
        self.last_request_at = time.time()
        if self.engine.alive():
            return
        with self.turn:
            self.ensure_loaded()

    def load_now(self) -> str:
        if not self.turn.try_acquire():
            raise ModelBusy("a request is running or queued")
        try:
            self.ensure_loaded()
            self.last_request_at = time.time()
            return "loaded"
        finally:
            self.turn.release()

    def unload(self) -> str:
        if not self.turn.try_acquire():
            raise ModelBusy("a request is running or queued")
        try:
            vision_done = True
            if self.vision is not None:
                vision_done = self.vision.stop()
            text_up = self.engine.alive() or self.engine.proc is not None
            if text_up:
                self.engine.close()
            if not vision_done:   # reported whatever the text engine's state ("not loaded" hid it)
                raise EngineStuck("the image encoder did not exit")
            if not text_up:
                return "not loaded"
            LOG.info("engine unloaded")
            return "unloaded"
        finally:
            self.turn.release()

    def vision_unload(self) -> str:
        if self.vision is None or not self.vision.alive():
            return "nothing"
        if not self.turn.try_acquire():
            raise ModelBusy("an image request is running; speech must wait")
        try:
            return self.vision.idle_down(force=True)
        finally:
            self.turn.release()

    def vision_idle_loop(self) -> None:
        v = self.vision
        if v is None:
            return

        def loop():
            while True:
                time.sleep(max(1.0, min(30.0, v.idle_s / 4)))
                try:
                    if v.alive() and time.time() - v.last_used >= v.idle_s and self.turn.try_acquire():
                        try:
                            v.idle_down()
                        finally:
                            self.turn.release()
                except Exception as e:  # noqa: BLE001 - tried again next round
                    LOG.warning("stopping the idle image encoder: %s", e)

        threading.Thread(target=loop, daemon=True, name="istos-vision-idle").start()

    # ---------------------------------------------------------------- budget
    def budget_of(self, req: dict) -> int | None:
        value = req.get("reasoning_budget_tokens")
        if value is None:
            value = self.default_budget
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"reasoning_budget_tokens={value!r}: expected a whole number of tokens (0: no budget)")
        return value if value > 0 else None

    # ---------------------------------------------------------------- prepare
    def prepare(self, req: dict, cancel: threading.Event) -> Prepared:
        """Everything that can refuse a request (HTTP 400/503) before any answer is sent."""
        bias = normalize_bias(req.get("logit_bias"), getattr(self.tok, "vocab_size", None))
        messages, tools, kw = chat_request(req)
        kw = apply_effort_map(kw, self.effort_map)
        self._unreadable_tool_images(messages, cancel)
        tc = req.get("tool_choice")
        if tc == "none" or (isinstance(tc, dict) and tc.get("type") == "none"):
            tools = None
        messages, validator = structured.prepare(req.get("response_format"), messages)
        if validator is not None and tools:
            raise ValueError("structured response_format with tools is not supported")
        self.load()
        max_new = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)
        if bias and self.engine.info.get("logit_bias") != 1:
            raise ValueError("logit_bias: this engine does not support token biases")
        budget = self.budget_of(req)
        check_sampling(req)
        ids = self.builder.encode(messages, tools, kw)
        sampling = dict(req)
        sampling.pop("img_keys", None)
        sources = image_sources(messages)
        emb_path, keys = None, None
        if sources:
            if self.vision is None:
                raise ValueError("this server has no image encoder configured, so it cannot read images")
            encoded = self._encode_images(sources, cancel)
            ids = self.builder.expand_images(ids, [n for _, n in encoded])
            keys = [Path(p).stem[:16] for p, _ in encoded]
            emb_path = encoded
        ctx = self.engine.max_context
        if ctx <= 0:
            if self.engine.starting:
                raise EngineStarting("the engine is starting; try again shortly")
            ctx = self.engine.known_context
            if ctx <= 0:
                raise EngineStarting("the engine is starting; try again shortly")
        room = ctx - CTX_SLACK - len(ids)
        if max_new <= 0:
            if room < 1:
                raise ValueError(f"request exceeds the context window: prompt ({len(ids)} tokens) leaves no room to "
                                 f"answer in the context ({ctx}); requests are never truncated")
            max_new = room
        elif max_new > room:
            raise ValueError(f"request exceeds the context window: prompt ({len(ids)} tokens) + max tokens "
                             f"({max_new}) exceeds the context ({ctx}); requests are never truncated. Send a smaller "
                             f"max_tokens (at most {max(0, room)} here)")
        prep = Prepared(ids=ids, thinking=kw.get("enable_thinking", True) is not False, tools=tools, max_new=max_new,
                        sampling=sampling, budget=budget, validator=validator, model=self.model)
        if emb_path:
            combined = Path(self.vision.dir) / f"req-{uuid.uuid4().hex[:16]}.sve"
            from .vision import combine
            combine([p for p, _ in emb_path], combined)
            prep.embeddings, prep.img_keys = str(combined), keys
            sampling["img_keys"] = keys
        return prep

    def _unreadable_tool_images(self, messages, cancel) -> None:
        """A picture a tool returned that cannot be read becomes a short note instead of failing every later turn
        of the conversation (a picture the user sends still fails the request)."""
        for m in messages:
            content = m.get("content")
            if m.get("role") != "tool" or not isinstance(content, list):
                continue
            for i, item in enumerate(content):
                if not isinstance(item, dict) or item.get("type") != "image":
                    continue
                why = "this server has no image encoder" if self.vision is None else None
                if why is None:
                    try:
                        self._encode_images([item["source"]], cancel)
                    except (ValueError, OSError, EngineDied, VisionDown) as e:
                        why = str(e)
                if why is not None:
                    LOG.info("a picture a tool returned was left out of the prompt")
                    content[i] = {"type": "text", "text": f"[image omitted: {why}]"}

    def _encode_images(self, sources, cancel):
        place = self.turn.enter()
        try:
            while not place.wait(QUEUE_POLL_S):
                if cancel.is_set():
                    raise ClientGone()
        except BaseException:
            if place.leave():
                self.turn.release()
            raise
        try:
            if cancel.is_set():
                raise ClientGone()
            try:
                return self.vision.encode_all(sources, cancel)
            except ConnectionAbortedError:
                raise ClientGone() from None
        finally:
            self.turn.release()

    def drop(self, prep: Prepared) -> None:
        """Remove the request's temporary picture embeddings. Idempotent, and it never raises: run() and the HTTP
        handler both call it (the handler covers a request whose run() never started), and the turn and the reply
        must not depend on a file removal. A failed removal is logged and left for the
        next call to retry."""
        if not prep.embeddings:
            return
        try:
            Path(prep.embeddings).unlink(missing_ok=True)
        except OSError as e:
            LOG.warning("could not remove a request's temporary image file (%s)", type(e).__name__)
            return
        prep.embeddings = None

    # ---------------------------------------------------------------- run
    def run(self, prep: Prepared, cancel: threading.Event):
        """Yields ("ping", None), ("event", Event) and finally ("done", {...})."""
        place = self.turn.enter()
        got = False
        beat = time.monotonic() + QUEUE_BEAT_S
        try:
            while True:
                if place.wait(max(0.0, min(QUEUE_POLL_S, beat - time.monotonic()))):
                    got = True
                    break
                if cancel.is_set():
                    break
                if time.monotonic() >= beat:
                    yield "ping", None
                    beat = time.monotonic() + QUEUE_BEAT_S
        except BaseException:
            if place.leave():
                self.turn.release()
            self.drop(prep)
            raise
        if not got and place.leave():
            got = True
        if got and cancel.is_set():
            self.turn.release()
            got = False
        if not got:
            self.drop(prep)
            yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None}
            return
        try:
            with self.status_lock:
                self.status.update(busy=True, started=time.time(), prompt_tokens=len(prep.ids), generated=0)
                self.engine.progress = None
            self.ensure_loaded()
            yield from self._generate(prep, cancel)
        finally:
            # The turn is released whatever the bookkeeping does (a failed file removal
            # used to skip the release and leave every later request waiting).
            try:
                with self.status_lock:
                    self.status["busy"] = False
                self.last_request_at = time.time()
                self.drop(prep)
            finally:
                self.turn.release()

    def _parser(self, prep: Prepared):
        """What splits the text of a reply into thinking, answer and tool calls."""
        return StreamParser(thinking=prep.thinking, tools=prep.tools, stream_tools=True, recover=self.recover_calls)

    def _generate(self, prep: Prepared, cancel: threading.Event):
        reply = _Reply(self, prep, cancel)
        yield from reply.write()
        finish = "cancel" if cancel.is_set() else reply.finish
        for ev in reply.parser.finish(finish):
            yield "event", ev
        last, n = merge_segments(reply.segments), len(reply.written)
        seen = len(prep.ids)
        if last.get("prompt_read") is not None and last.get("finish") == "cancel":
            seen = min(seen, int(last.get("reused") or 0) + int(last["prompt_read"]))
        timings = timings_of(seen, n, last) if reply.segments else None
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings}
        if finish == "length":
            done["stop_detail"] = reply.stop_detail
        with self.status_lock:
            self.totals["requests"] += 1
            self.totals["prompt_tokens"] += seen
            self.totals["output_tokens"] += n
            self.totals["reused"] += int(last.get("reused") or 0)
            self.history.append(request_record(time.time(), self.status.get("started"), finish, seen, n, last,
                                               timings))
        LOG.info("request done: finish=%s prompt=%d output=%d reused=%s", finish, len(prep.ids), n, last.get("reused"))
        yield "done", done

    def _low_effort_prompt(self, ids: list[int], generated: list[int]):
        end = self.tok.encode("<|im_end|>", parse_special=True)
        if len(end) != 1 or end[0] not in ids:
            return None
        head = ids[:ids.index(end[0])]
        if not self.tok.decode(head).startswith("<|im_start|>system\n"):
            return None
        old = self.tok.encode(XHIGH_SENTENCE, parse_special=False)
        new = self.tok.encode(LOW_SENTENCE, parse_special=False)
        for i in range(len(head) - len(old) + 1):
            if head[i:i + len(old)] == old:
                return ids[:i] + new + ids[i + len(old):] + list(generated)
        return None

    # ---------------------------------------------------------------- OpenAI shapes
    def chunks(self, prep: Prepared, cancel: threading.Event):
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())

        def chunk(delta, finish=None):
            return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": prep.model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        yield chunk({"role": "assistant", "content": ""})
        count = 0
        index_of: dict[str, int] = {}
        completed: set[str] = set()
        ended = False
        for kind, x in self.run(prep, cancel):
            if kind == "ping":
                yield None
            elif kind == "event":
                ev: Event = x
                if ev.kind == "reasoning" and ev.text:
                    yield chunk({"reasoning_content": ev.text})
                elif ev.kind == "content" and ev.text:
                    yield chunk({"content": ev.text})
                elif ev.kind == "tool_start":
                    index_of[ev.call.id] = count
                    count += 1
                    yield chunk({"tool_calls": [{"index": index_of[ev.call.id], "id": ev.call.id, "type": "function",
                                                 "function": {"name": ev.call.name, "arguments": ""}}]})
                elif ev.kind == "tool_args":
                    yield chunk({"tool_calls": [{"index": index_of[ev.call.id], "function": {"arguments": ev.text}}]})
                elif ev.kind == "tool_call" and ev.call.id in index_of:
                    completed.add(ev.call.id)
                elif ev.kind == "tool_call":
                    yield chunk({"tool_calls": [{"index": count, "id": ev.call.id, "type": "function",
                                                 "function": {"name": ev.call.name, "arguments":
                                                              json.dumps(ev.call.arguments, ensure_ascii=False)}}]})
                    count += 1
            else:
                whole = count and index_of.keys() <= completed
                finish = "tool_calls" if whole and x["finish"] == "stop" else \
                    ("stop" if x["finish"] == "cancel" else x["finish"])
                last = chunk({}, finish)
                pt = len(prep.ids)
                last["usage"] = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                                 "total_tokens": pt + x["completion_tokens"],
                                 "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0}}
                if x.get("timings"):
                    last["timings"] = x["timings"]
                if x.get("stop_detail"):
                    last["choices"][0]["stop_detail"] = x["stop_detail"]
                ended = True
                yield last
        if not ended and not cancel.is_set():
            raise EngineDied("the engine ended the request without an answer")


def _valid_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def collect(chunks) -> dict:
    """A whole chat.completion from the stream's chunks (non-streaming requests)."""
    content, reasoning, calls_by_index, last = [], [], {}, None
    for c in chunks:
        if c is None:
            continue
        d = c["choices"][0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:
            cur = calls_by_index.setdefault(tc.get("index", len(calls_by_index)),
                                            {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    calls = [calls_by_index[i] for i in sorted(calls_by_index)]
    if last["choices"][0]["finish_reason"] != "tool_calls":
        calls = [c for c in calls if _valid_json(c["function"]["arguments"])]
    msg = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"]}],
           "usage": last["usage"]}
    if last["choices"][0].get("stop_detail"):
        out["choices"][0]["stop_detail"] = last["choices"][0]["stop_detail"]
    if last.get("timings"):
        out["timings"] = last["timings"]
    return out


def validated_chunks(chunks, validator):
    """Hold a structured answer back until it validates: keep-alives meanwhile, then the canonical JSON."""
    held = []
    beat = time.monotonic()
    try:
        for c in chunks:
            if c is not None:
                held.append(c)
            if c is None or time.monotonic() - beat >= 1:
                beat = time.monotonic()
                yield None
        whole = collect(held)
        choice = whole["choices"][0]
        try:
            text = structured.validate(choice["message"]["content"], validator, choice["finish_reason"])
        except structured.StructuredOutputFailed as e:
            e.stop_detail = choice.get("stop_detail")
            raise
        yield held[0]
        delta = {"content": text}
        if choice["message"].get("reasoning_content"):
            delta["reasoning_content"] = choice["message"]["reasoning_content"]
        yield {**held[0], "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        yield held[-1]
    finally:
        chunks.close()


__all__ = ["Service", "Turn", "ModelBusy", "ClientGone", "collect", "validated_chunks", "engine_keys",
           "PromptError", "IMAGE_PAD"]
