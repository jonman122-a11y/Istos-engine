"""Opt-in adaptive native MTP confidence gating for a validated modern IQ3 Desktop.

The threshold is a minimum probability for each draft. It can shorten the
verification window, and it changes when the engine waits for the drafter.
The native target still checks every offered draft. This does not set a width.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
import math
from pathlib import Path
from statistics import median
import time


_THRESHOLD = 0.20
_MIN_WIN = 0.08
_TTL_S = 30 * 60
_ASSET_FLAGS = ("--native", "--ple-gguf", "--pack", "--expert-profile")
_PRESET_FLAGS = ("--expert-cache", "--max-context", "--kv", "--resident-budget-gib",
                 "--spec", "--spec-min-p", "--suffix-draft")
_BINARIES = {"istos-qwen4.exe", "istos-qwen4-sm120.exe"}
_ENV = {"QE_SETTINGS": "none", "QE_LOG": "0", "QE_WS_TRIM_BELOW_GIB": "6",
        "QE_WS_TRIM_MODE": "regulate", "QE_HANG_SECONDS": "300"}
_COMPACT_ENV = {"QE_CONV_CHECKPOINTS": "0", "QE_PROMPT_CHUNK": "256", "QE_PROMPT_KEEP_FREE_MIB": "1536"}
_GREEDY_KEYS = " top_k=1 ckpt=0"
_DESKTOP_KEYS = " temperature=0.6 top_p=0.95 ckpt=0"


def _ready(cfg, engine):
    preset = cfg.get("desktop_preset") or {}
    args, env, exe = cfg.get("args"), cfg.get("env"), cfg.get("exe")
    if (cfg.get("model_name") != "Qwen4-35B-A3B-IQ3_XXS" or cfg.get("vision")
            or cfg.get("gpu") != 0 or not isinstance(exe, str)
            or Path(exe).name not in _BINARIES or preset.get("binary") != Path(exe).name
            or preset.get("backend") not in (None, "cuda") or type(args) is not list
            or len(args) != 2 * (len(_ASSET_FLAGS) + len(_PRESET_FLAGS) + 1)
            or not all(isinstance(a, str) and a for a in args)
            or tuple(args[::2]) != (*_ASSET_FLAGS, *_PRESET_FLAGS, "--mtp")
            or args[8:-2] != preset.get("args") or env != preset.get("env")):
        return None
    normal = {**_ENV, "QE_HEAD_SPLIT": "1"}
    compact = {**_ENV, **_COMPACT_ENV, "QE_HEAD_SPLIT": "0"}
    if env not in (normal, compact):
        return None
    flags = dict(zip(args[::2], args[1::2], strict=True))
    if (flags["--spec"] != "3" or flags["--spec-min-p"] != "0" or flags["--suffix-draft"] != "0"
            or flags["--kv"] != "int8" or flags["--expert-cache"] != str(preset.get("slots"))
            or flags["--max-context"] != str(preset.get("context"))
            or flags["--resident-budget-gib"] != str(preset.get("host_budget_gib"))):
        return None
    expected = {"context": preset.get("context"), "kv": "int8", "mode": "canonical", "spec": 3}
    info = engine.info
    if (not engine.alive() or engine.proc is None or engine.argv != [exe, "--serve", *args]
            or engine.max_context != expected["context"] or type(engine.max_context) is not int
            or engine.max_context < 4096
            or not all(info.get(k) == v for k, v in expected.items())
            or info.get("spec_min_p") not in (0, "0.00")
            or info.get("engine") != "istos-0.0.1"
            or type(info.get("expert_slots")) is not int or info["expert_slots"] <= 0):
        return None
    active_env = {k: v for k, v in engine.env.items() if k.upper().startswith(("QE_", "STRATA_", "ISTOS_"))}
    if active_env != env:
        return None
    # INFO mtp_max is unpopulated on this backend. The pinned runtime in argv
    # and actual positive offer records are both required to establish drafting.
    return (engine.proc, tuple(engine.argv), tuple(sorted(env.items())), engine.max_context, info["expert_slots"], info.get("engine"))


@dataclass(frozen=True)
class Probe:
    """Synthetic prompt IDs and generation cap. The caller owns the tokenizer."""

    ids: tuple[int, ...]
    cap: int


@dataclass(frozen=True)
class _Sample:
    ids: tuple[int, ...]
    finish: str
    elapsed: float
    offered: int
    accepted: int

    @property
    def identity(self):
        return self.ids, self.finish


def _sample(engine, probe, candidate, cancel, clock, sampling):
    before = engine.done_seq
    keys = _GREEDY_KEYS if sampling == "greedy" else _DESKTOP_KEYS + " seed=8241"
    if candidate:
        keys += f" spec_min_p={_THRESHOLD}"
    started = clock()
    ids = []
    with closing(engine.generate(list(probe.ids), probe.cap, keys, cancel)) as stream:
        for token in stream:
            if cancel.is_set():
                return None
            if token is None:
                continue
            if type(token) is not int or token < 0 or len(ids) >= probe.cap:
                return None
            ids.append(token)
    elapsed = clock() - started
    if (cancel.is_set() or not engine.alive() or engine.done_seq != before + 1
            or not ids or not math.isfinite(elapsed) or elapsed <= 0):
        return None
    done = engine.last
    offered, accepted = done.get("drafts_offered"), done.get("drafts_accepted")
    if (done.get("finish") not in ("stop", "length") or done.get("generated") != len(ids)
            or done.get("prompt_tokens") != len(probe.ids) or engine.reused != 0 or done.get("reused") != 0
            or type(offered) is not int or type(accepted) is not int or not 0 <= accepted <= offered):
        return None
    if done["finish"] == "length" and len(ids) != probe.cap:
        return None
    if done.get("prompt_read", len(probe.ids)) != len(probe.ids):
        return None
    return _Sample(tuple(ids), done["finish"], elapsed, offered, accepted)


def _valid_probe(probe, ctx):
    return (isinstance(probe, Probe) and isinstance(probe.ids, tuple) and 1 <= len(probe.ids) <= 128
            and type(probe.cap) is int and 12 <= probe.cap <= 64 and len(probe.ids) + probe.cap + 8 <= ctx
            and all(type(i) is int and 0 <= i <= 2**31 - 1 for i in probe.ids))


@dataclass
class DraftTune:
    """In-memory evidence. A basis pins the model, draft, binary and hardware."""

    _basis: str
    _launch: tuple
    _checked: float
    _clock: Callable[[], float]
    _sampling: str
    _stock_s_per_token: float
    _prompt_range: tuple[int, int]
    _cap_range: tuple[int, int]
    _output_range: tuple[int, int]
    warm_gain: float
    retired: str | None = None
    _slow: int = 0

    def expire(self, basis):
        if self.retired is None and (basis != self._basis or self._clock() - self._checked > _TTL_S):
            self.retired = "stale_evidence"
        return self.retired is not None

    def request_keys(self, keys, *, cfg, engine, basis, prompt_tokens, max_new,
                     enabled=False, eligible=False, explicit=False):
        """Return (keys, applied). eligible attests fresh, nonmanual text without reuse."""
        if enabled is not True or self.expire(basis):
            return keys, False
        if eligible is not True or explicit:
            return keys, False
        if (type(prompt_tokens) is not int or not self._prompt_range[0] <= prompt_tokens <= self._prompt_range[1]
                or type(max_new) is not int or not self._cap_range[0] <= max_new <= self._cap_range[1]):
            return keys, False
        fields = keys.split()
        required = {"ckpt=0"} if self._sampling == "greedy" else set(_DESKTOP_KEYS.split())
        allowed = required | ({"top_k=1", "top_k=20"} if self._sampling == "greedy" else {"top_k=20"})
        if not required <= set(fields) <= allowed or len({field.partition("=")[0] for field in fields}) != len(fields):
            return keys, False
        if _ready(cfg, engine) != self._launch:
            self.retired = "stale_launch"
            return keys, False
        return f"{keys} spec_min_p={_THRESHOLD}", True

    def observe(self, *, applied, basis, done, wall_s):
        """Track end-to-end GEN time for comparable requests that used the pilot."""
        if not applied or self.expire(basis):
            return
        if done.get("finish") == "nonfinite":
            self.retired = "nonfinite"
            return
        prompt, generated = done.get("prompt_tokens"), done.get("generated")
        if (done.get("finish") not in ("stop", "length") or done.get("reused") != 0
                or type(prompt) is not int or not self._prompt_range[0] <= prompt <= self._prompt_range[1]
                or type(generated) is not int or not self._output_range[0] <= generated <= self._output_range[1]
                or done.get("prompt_read", prompt) != prompt
                or type(wall_s) not in (int, float) or not math.isfinite(wall_s) or wall_s <= 0):
            return
        slow = wall_s / generated > self._stock_s_per_token * 1.25
        self._slow = self._slow + 1 if slow else 0
        if self._slow >= 3:
            self.retired = "high_wall_cost"


def calibrate(cfg, engine, probes, cancel, *, basis, enabled=False, validated=False,
              sampling="greedy", clock=time.perf_counter, measure=None):
    """Try ABBA on one dedicated ready worker. Return a tune or None (stock).

    validated attests a recognized, matching, verified Desktop IQ3 MTP build
    and local assets. basis must change with model/draft/binary/hardware
    identity. Rechecked launch fields are not substitutes for those pins.
    Probe order is one warmup, then two timed prompts. "desktop" explicitly
    measures the neutral 0.6/0.95 sampler with a fixed comparison seed.
    Engine errors propagate to the owner of the worker; insufficient evidence
    simply selects stock.
    """
    if (enabled is not True or validated is not True or not isinstance(basis, str)
            or not basis or sampling not in ("greedy", "desktop") or cancel.is_set()):
        return None
    launch = _ready(cfg, engine)
    if launch is None:
        return None
    if (not isinstance(probes, (list, tuple)) or len(probes) != 3
            or not all(_valid_probe(p, engine.max_context) for p in probes)
            or len({p.ids for p in probes}) != 3):
        return None
    proc = engine.proc
    blocks = []
    for candidate in (False, True, True, False):
        samples = []
        for probe in probes:
            if cancel.is_set() or engine.proc is not proc or _ready(cfg, engine) != launch:
                return None
            sample = _sample(engine, probe, candidate, cancel, clock, sampling)
            if sample is None or engine.proc is not proc:
                return None
            if measure is not None:
                measure(dict(arm="threshold" if candidate else "fixed", block=len(blocks),
                             probe=len(samples), prompt=len(probe.ids), generated=len(sample.ids),
                             finish=sample.finish, wall_ms=sample.elapsed * 1000, offered=sample.offered,
                             accepted=sample.accepted, prompt_ms=engine.last.get("prompt_ms"),
                             decode_ms=engine.last.get("decode_ms"),
                             parity=not blocks or sample.identity == blocks[0][len(samples)].identity))
            samples.append(sample)
        blocks.append(samples)

    first = [s.identity for s in blocks[0]]
    if any([s.identity for s in b] != first for b in blocks[1:]):
        return None
    gains = []
    stock_rates = []
    for stock, tuned in ((blocks[0][1:], blocks[1][1:]), (blocks[3][1:], blocks[2][1:])):
        stock_offers, tuned_offers = (sum(s.offered for s in pair) for pair in (stock, tuned))
        if not 0 < tuned_offers < stock_offers:
            return None
        stock_wall, tuned_wall = (sum(s.elapsed for s in pair) for pair in (stock, tuned))
        gain = 1 - tuned_wall / stock_wall
        if gain < _MIN_WIN or any(b.elapsed > a.elapsed * 1.10 for a, b in zip(stock, tuned, strict=True)):
            return None
        gains.append(gain)
        stock_rates.append(stock_wall / sum(len(s.ids) for s in stock))
    if max(stock_rates) > min(stock_rates) * 1.25:
        return None

    prompt_sizes = [len(p.ids) for p in probes[1:]]
    caps = [p.cap for p in probes[1:]]
    output_sizes = [len(s.ids) for s in blocks[0][1:]]
    return DraftTune(
        basis, launch, clock(), clock, sampling, median(stock_rates), (min(prompt_sizes), max(prompt_sizes)),
        (min(caps), max(caps)), (min(output_sizes), max(output_sizes)), min(gains),
    )
