"""Local IQ3 tuning and placement diagnostics. No prompts, output IDs or command lines in profiles."""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

SCHEMA = 2
VULKAN_DEPTHS = (1, 4, 8, 16, 32)


def vulkan_depths(free_mib):
    # 512 MiB per target block and 1 GiB for runtime allocations. The native
    # loader independently rechecks this before opening any weights.
    if type(free_mib) is not int:
        return ()
    return tuple(n for n in VULKAN_DEPTHS if 1024 + 512 * n <= free_mib)


def _depth_key(key, layers):
    if not layers:
        return key
    return hashlib.sha256(f"{key}:vk03:{layers}".encode("ascii")).hexdigest()


# Only these choices can ever become an automatic launch setting.
_PERSIST = {"cpu": ("workers", "batch", "vulkan"), "pascal": ("workers",)}
_DIAGNOSTIC = ("placement", "split", "hot")
_CPU = ["--ctx", "1024", "--threads", "4", "--batch", "16"]
_PASCAL = ["--expert-cache", "960", "--max-context", "4096", "--kv", "int8",
           "--spec", "2", "--spec-min-p", "0", "--suffix-draft", "0",
           "--lookup-chain", "0", "--resident-budget-gib", "28", "--pcie-frac", "0"]
_FILES = ("tokenizer.json", "vocab.json", "merges.txt", "token_type.json", "chat_template.jinja")
_PACK = ("dense.bin", "index.txt", "native_experts.txt", "expert-profile-neutral.bin")
# One warmup, two timed probes and one independent confirmation input.
_PROBES = (("Count from one to ten.", 3),
           ("List the numbers one through thirty in order, separated by commas.", 16),
           ("Write Python code for a function that sums the even numbers in a list.", 16),
           ("List twelve distinct colours in alphabetical order, one per line.", 16))


# Use ten distinct inputs for the CPU/Vulkan comparison. These are capped
# generation workloads, so measure agreement, never infer answer correctness.
_VULKAN_PROBES = _PROBES[:3] + (
    ("List the first ten positive multiples of three in order.", 12),
    ("Give three short reasons to use version control.", 12),
    ("Write a SQL query that counts rows by city in the table stores.", 12),
    ("List all the months in reverse order, starting with December.", 12),
    ("Explain how to check that a list of integers is sorted.", 12),
    ("Give the first eight square numbers, separated by commas.", 12),
    _PROBES[-1],
)

_BATCH_PROBES = (
    ("Describe how a shared library organises its books into small labelled sections. "
     "Give two examples and include a short explanation of the advantages.", 4),
    ("A small factory packs six red, three blue and seven green parts in every box. "
     "It ships twelve boxes on Monday and twenty on Tuesday. Show your calculations "
     "and list the total quantities by colour in a table.", 16),
    ("Design a function that returns the first missing positive integer in a list. "
     "Numbers can be duplicated, negative or out of order. Use Python and do not "
     "sort or modify the list. Explain the data structure and show code.", 16),
    ("Consider the words river, walnut, cloud, meadow, fox, bridge, garden, cherry, "
     "compass, acorn, field and willow. Write them as a numbered list in alphabetical "
     "order. Include the initial letter next to each item.", 16),
)


class TrialError(ValueError):
    """Only a closed stage name may cross into a peer report."""


class _OutputMismatch(TrialError):
    """A fully completed probe disagreed with the reference."""

    def __init__(self, probe):
        super().__init__("output_mismatch")
        self.probe = probe


def _check(ok, stage):
    if not ok:
        raise TrialError(stage)


def _supported(cfg, hw):
    preset = cfg.get("desktop_preset") or {}
    backend = preset.get("backend")
    args = list(cfg.get("args") or [])
    env = cfg.get("env", {})
    if (cfg.get("model_name") != "Qwen4-35B-A3B-IQ3_XXS" or cfg.get("vision")
            or env != preset.get("env") or (os.cpu_count() or 1) < 4):
        return None
    if backend == "cpu":
        flags, tail, binary = ["--native-gguf", "--ple-gguf"], _CPU, "istos-cpu.exe"
        if env or (hw.get("free_ram_mib") or 0) < 5120:
            return None
    elif backend == "pascal":
        flags = ["--native", "--ple-gguf", "--pack", "--expert-profile"]
        tail, binary = _PASCAL, "pascal/istos-qwen4.exe"
        if (hw.get("compute") != "6.1" or (hw.get("free_vram_mib") or 0) < 5120
                or (hw.get("free_ram_mib") or 0) < 35840 or not hw.get("driver")
                or cfg.get("gpu") != 0 or env.get("QE_SETTINGS") != "none"
                or env.get("QE_GRAPHS") != "0" or env.get("STRATA_IQ_MT_MIN") != "1"
                or any("WORKER" in k.upper() or "THREAD" in k.upper() for k in env)):
            return None
    else:
        return None
    n = len(flags) * 2
    if (preset.get("binary") != binary or not Path(cfg["exe"]).as_posix().endswith("/" + binary)
            or args[:n:2] != flags or args[n:] != tail or preset.get("args") != tail):
        return None
    return backend


def _key(cfg, hw, backend):
    args = cfg["args"]
    assets = [Path(args[1]), Path(args[3])]
    if backend == "pascal":
        assets.extend(Path(args[5]) / name for name in _PACK)
    assets.extend(Path(cfg["tokenizer"]) / name for name in _FILES)
    stamps = []
    for path in assets:
        st = path.stat()
        stamps.append((str(path), st.st_size, st.st_mtime_ns))
    with open(cfg["exe"], "rb") as stream:
        binary = hashlib.file_digest(stream, "sha256").hexdigest()
    hardware = [os.environ.get("PROCESSOR_IDENTIFIER"), os.cpu_count(), hw.get("ram_mib")]
    if backend == "pascal":
        hardware.extend(hw.get(k) for k in ("gpu", "compute", "vram_mib", "driver"))
    basis = [SCHEMA, backend, binary, args, cfg["env"], hardware, stamps]
    return hashlib.sha256(json.dumps(basis, sort_keys=True).encode()).hexdigest()


def _read(path, key, backend):
    try:
        with path.open("rb") as stream:
            raw = stream.read(1025)
        if len(raw) > 1024:
            return None
        doc = json.loads(raw)
        fields = {"schema", "key", "decision", "stock_ms", "target"}
        if type(doc) is dict and doc.get("target") == "vulkan":
            fields.add("layers")
            depth = doc.get("layers")
            allowed = VULKAN_DEPTHS if doc.get("decision") == "candidate" else (0,)
            if type(depth) is not int or depth not in allowed:
                return None
        if (type(doc) is dict and set(doc) == fields
                and type(doc["schema"]) is int and doc["schema"] == SCHEMA and (key is None or doc["key"] == key)
                and doc["decision"] in ("stock", "candidate") and doc["target"] in _PERSIST[backend]
                and type(doc["stock_ms"]) in (float, int) and 0 < doc["stock_ms"] < 60000):
            return doc
    except (OSError, ValueError, RecursionError):
        pass
    return None


def _save(path, key, decision, stock_ms, target, layers=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = dict(schema=SCHEMA, key=key, decision=decision, stock_ms=stock_ms, target=target)
    if target == "vulkan":
        doc.update(layers=layers, key=_depth_key(key, layers))
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(json.dumps(doc, allow_nan=False).encode())
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            tmp.close()
            Path(tmp.name).unlink(missing_ok=True)


def _vulkan_path(cfg):
    # The separate signed peer kit can supply its own trusted executable path.
    exe = Path(cfg.get("vulkan_exe", Path(cfg["exe"]).with_name("istos-vulkan.exe")))
    _check(exe.is_absolute() and exe.name == "istos-vulkan.exe" and exe.is_file(), "vulkan_unavailable")
    return exe


def vulkan_env(env, expected=None, layers=0):
    clean = {k: v for k, v in env.items()
             if not k.upper().startswith(("GGML_", "VK_", "VULKAN_", "ISTOS_VK_"))}
    if expected is not None:
        _check(type(layers) is int and layers in VULKAN_DEPTHS, "vulkan_depth")
        clean["ISTOS_VK_EXPECT"] = expected
        clean["ISTOS_VK_LAYERS"] = str(layers)
    return clean


def probe_vulkan(exe, cancel=None):
    """Probe an optional trusted executable without weights. Keep the key private."""
    from . import winjob
    if cancel is not None:
        _check(not cancel.is_set(), "cancelled")
    if os.name == "nt":
        _check((Path(os.environ.get("SystemRoot", r"C:\Windows")) /
                "System32/vulkan-1.dll").is_file(), "vulkan_unavailable")
    try:
        with subprocess.Popen([str(exe), "--vulkan-probe"], stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=vulkan_env(os.environ),
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            try:
                winjob.contain(proc)
                end = time.monotonic() + 20
                while True:
                    if cancel is not None:
                        _check(not cancel.is_set(), "cancelled")
                    _check(time.monotonic() < end, "vulkan_probe")
                    try:
                        output, _ = proc.communicate(timeout=.25)
                        break
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
            _check(proc.returncode == 0, "vulkan_unavailable")
        _check(len(output) <= 512, "vulkan_probe")
        data = json.loads(output)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, UnicodeError) as exc:
        raise TrialError("vulkan_probe") from exc
    fields = {"vendor", "device", "driver", "api", "total_mib", "free_mib"}
    _check(type(data) is dict and set(data) == fields | {"key"}
           and all(type(data[k]) is int and 0 <= data[k] <= 0xffffffff for k in fields)
           and data["vendor"] and data["api"] >= (1 << 22) + (2 << 12)
           and data["free_mib"] <= data["total_mib"]
           and isinstance(data["key"], str) and len(data["key"]) == 64
           and all(c in "0123456789abcdef" for c in data["key"]), "vulkan_probe")
    _check(data["free_mib"] >= 1536, "vulkan_headroom")
    return data


def _vulkan_binding(cfg, hw, base, cancel=None):
    exe = _vulkan_path(cfg)
    with exe.open("rb") as stream:
        binary = hashlib.file_digest(stream, "sha256").hexdigest()
    device = probe_vulkan(exe, cancel)
    identity = device["key"]
    _check(hw.get("vulkan_key", identity) == identity, "vulkan_device_changed")
    # Headroom changes between loads. Recheck it but never use it as a stable identifier.
    stable = {k: v for k, v in device.items() if k != "free_mib"}
    digest = hashlib.sha256(json.dumps([base, binary, stable], sort_keys=True).encode()).hexdigest()
    return digest, identity, vulkan_depths(device["free_mib"])


def _variant(argv, backend, target, ranking=None):
    args = list(argv)
    if target == "vulkan" and backend == "cpu":
        args[0] = str(Path(args[0]).with_name("istos-vulkan.exe"))
    elif target == "workers" and backend == "cpu":
        args[-3] = "3"  # validated --threads 4 --batch 16 tail
    elif target == "batch" and backend == "cpu":
        args[-1] = "32"
    elif target == "workers" and backend == "pascal":
        args.extend(["--pool-workers", "4"])
    elif target == "placement" and backend == "pascal":
        args[args.index("--expert-cache") + 1] = "832"
    elif target == "split" and backend == "pascal":
        args[-1] = "0.25"
    elif target == "hot" and backend == "pascal" and ranking:
        args[args.index("--expert-profile") + 1] = str(ranking)
    else:
        raise TrialError("unsupported_target")
    return args


class Tuning:
    """Apply a single measured choice at load, never during an active request."""

    def __init__(self, cfg, hw, directory, backend, *, allow_vulkan=False):
        self.layers = 0
        self.allow_vulkan = allow_vulkan and backend == "cpu"
        self.adapter = None
        self.backend = backend
        self.target = 'workers'
        self.path = Path(directory) / (backend + ".json")
        self.key = self.base = _key(cfg, hw, backend)
        self.cfg = cfg
        self.hw = dict(hw)
        self.original = [cfg["exe"], "--serve", *cfg["args"]]
        self.samples = self.slow = 0
        self.rollback = self.chosen = False
        self.source = "default"

    def _candidate(self):
        args = _variant(self.original, self.backend, self.target)
        if self.target == "vulkan":
            args[0] = str(self.cfg.get("vulkan_exe", args[0]))
        return args

    def launch(self, argv):
        self.adapter = None
        self.layers = 0
        allowed = (self.original, self._candidate())
        if list(argv) not in allowed or (not self.chosen and list(argv) != self.original):
            self.chosen = False
            self.source = "override"
            return list(argv)
        # A hint only. Never construct executable paths or flags from the cache.
        doc = None if self.rollback else _read(self.path, None, self.backend)
        if doc:
            try:
                key = _key(self.cfg, self.hw, self.backend)
                _check(key == self.base, "changed_assets")
                adapter = None
                if doc["target"] == "vulkan":
                    _check(self.allow_vulkan, "unsupported_target")
                    key, adapter, allowed_depths = _vulkan_binding(self.cfg, self.hw, key)
                    _check(not doc["layers"] or doc["layers"] in allowed_depths, "vulkan_headroom")
                _check(doc["key"] == _depth_key(key, doc.get("layers", 0)), "changed_assets")
                self.key = key
                if doc["decision"] == "candidate":
                    self.adapter = adapter
                    self.layers = doc.get("layers", 0)
            except (OSError, ValueError):
                doc = None
        self.target = doc["target"] if doc else "workers"
        self.chosen = bool(doc and doc["decision"] == "candidate")
        self.source = "rollback" if self.rollback else ("local" if doc else "default")
        self.stock_ms = doc["stock_ms"] if doc else 0
        self.samples = self.slow = 0
        return self._candidate() if self.chosen else list(self.original)

    def reject(self):
        if self.chosen and not self.rollback:
            self.rollback = True
            try:
                doc = _read(self.path, _depth_key(self.key, self.layers), self.backend)
                if doc and doc["target"] == self.target and doc["stock_ms"] == self.stock_ms:
                    _save(self.path, self.key, "stock", self.stock_ms, self.target)
            except OSError:
                self.source = "memory-only"

    def observe(self, done):
        if not self.chosen or self.rollback:
            return
        if done["finish"] == "nonfinite":
            self.reject()
            return
        n, elapsed = done["generated"], done["decode_ms"]
        if (done["finish"] not in ("length", "stop") or not 12 <= n <= 64
                or not 1 <= done["prompt_tokens"] <= 128 or done.get("drafts_offered")
                or done.get("reused") or not math.isfinite(elapsed) or elapsed <= 0):
            return
        self.samples += 1
        self.slow = self.slow + 1 if elapsed / (n - 1) > self.stock_ms * 1.25 else 0
        if self.slow >= 3:
            self.reject()

    def summary(self):
        # Pascal zero means native auto selection, not zero active threads.
        cpu = self.backend == "cpu"
        workers = (3 if self.chosen and self.target == "workers" else 4) if cpu else (4 if self.chosen else 0)
        batch = (32 if self.chosen and self.target == "batch" else 16) if cpu else 0
        return dict(decision="candidate" if self.chosen else "stock", workers=workers,
                    target=self.target, batch=batch, units=0 if cpu else 960,
                    **({"layers": self.layers} if self.target == "vulkan" else {}),
                    samples=self.samples, rollback=self.rollback, source=self.source)


def configure(cfg, hw, directory, *, managed=False, allow_vulkan=False):
    """Desktop opt-in only. Direct service configs and explicit command lines win."""
    if not managed:
        return cfg
    try:
        backend = _supported(cfg, hw)
        if backend:
            return dict(cfg, _autotune=Tuning(cfg, hw, directory, backend, allow_vulkan=allow_vulkan))
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return cfg


def _probes(cfg, target):
    from .tokenizer import Tokenizer

    tokenizer = Tokenizer(cfg["tokenizer"])
    questions = {"batch": _BATCH_PROBES, "vulkan": _VULKAN_PROBES}.get(target, _PROBES)
    return [(tokenizer.encode("<|im_start|>user\n" + text + "<|im_end|>\n"
                              "<|im_start|>assistant\n<think></think>", parse_special=True), cap)
            for text, cap in questions]


def _ready(engine, backend, alternate_workers, vulkan=False):
    if vulkan:
        expect = dict(context=1024, kv="fp16", spec=0, pool_workers=4,
                      engine="istos-vulkan-qwen4-03", mode="vulkan")
    elif backend == "cpu":
        expect = dict(context=1024, kv="fp16", spec=0, pool_workers=3 if alternate_workers else 4,
                      engine="istos-cpu-qwen4-04", mode="cpu")
    else:
        expect = dict(context=4096, kv="int8", spec=2, pool_workers=4 if alternate_workers else 0,
                      engine="istos-0.0.1", mode="canonical")
    _check(engine.max_context == expect["context"] and
           all(engine.info.get(k) == v for k, v in expect.items()), "engine_settings")


def _request(engine, ids, cap, cancel, batch):
    _check(not cancel.is_set(), "cancelled")
    seq = engine.done_seq
    start = time.perf_counter()
    first = None
    tokens = []
    position = 0
    for token in engine.generate(ids, cap, " top_k=1 ckpt=0", cancel):
        if token is None and batch and engine.progress:
            end, total = engine.progress
            if end != position:
                _check(total == len(ids) and end == min(position + batch, total), "prompt_chunks")
                position = end
        if token is not None:
            if first is None:
                first = time.perf_counter()
            tokens.append(token)
    elapsed = (time.perf_counter() - start) * 1000
    _check(not cancel.is_set(), "cancelled")
    _check(not batch or (position == len(ids) and position > 32), "prompt_chunks")
    d = engine.last
    _check(engine.done_seq == seq + 1 and 2 <= len(tokens) == d["generated"] <= cap
           and d["prompt_tokens"] == len(ids) and d["finish"] in ("length", "stop")
           and (d["finish"] == "stop" or len(tokens) == cap)
           and not (engine.reused or d.get("reused") or d.get("drafts_offered") or d.get("drafts_accepted"))
           and all(0 < v < 600000 for v in (d["decode_ms"], d["prompt_ms"], elapsed)),
           "probe_incomplete")
    return ((tokens, d["finish"]), elapsed, (first - start) * 1000, d["decode_ms"], len(tokens) - 1)


def _run(cfg, backend, target, candidate, probes, reference, before_start, cancel, ranking,
         binding=None, layers=0):
    from .engine import from_config

    _check(not cancel.is_set(), "cancelled")
    before_start()
    _check(not cancel.is_set(), "cancelled")
    engine = from_config(dict(cfg, log=None), start_tries=1)
    engine.env = {k: v for k, v in engine.env.items()
                  if not k.upper().startswith(("QE_", "STRATA_", "ISTOS_")) or k in cfg["env"]}
    engine.start_cancel = cancel
    vulkan = target == "vulkan" and candidate
    if candidate and not engine.tuning:
        engine.argv = _variant(engine.argv, backend, target, ranking)
        if vulkan:
            engine.argv[0] = str(_vulkan_path(cfg))
            engine.env = vulkan_env(engine.env, binding, layers)
    vulkan_ops = prompt_ops = decode_ops = weight_bytes = 0
    try:
        start = time.perf_counter()
        engine.start()
        load_ms = (time.perf_counter() - start) * 1000
        _ready(engine, backend, candidate and target == "workers", vulkan)
        if vulkan:
            _check(engine.argv[0] == str(_vulkan_path(cfg))
                   and engine.env.get("ISTOS_VK_EXPECT") == binding
                   and engine.env.get("ISTOS_VK_LAYERS") == str(layers), "vulkan_device_changed")
        batch = (32 if candidate else 16) if target == "batch" else 0
        slots = engine.info.get("expert_slots", 0)
        if backend == "pascal":
            share = "0.25" if target == "split" and candidate else "0.00"
            _check(0 < slots < 10240 and engine.info.get("pcie_frac") == share
                   and engine.info.get("mtp_max") == 0, "placement")
        if not reference:
            reference.append({"stock": slots})
        if target == "placement" and candidate:
            _check(slots < reference[0]["stock"] and
                   reference[0].setdefault("smaller", slots) == slots, "placement_unchanged")
        else:
            _check(reference[0]["stock"] == slots, "placement_changed")
        results = []
        different = 0
        for i, (ids, cap) in enumerate(probes, 1):
            row = _request(engine, ids, cap, cancel, batch)
            if vulkan:
                ops = engine.last.get("vulkan_ops")
                _check(type(ops) is int and ops > 0, "vulkan_no_work")
                last = engine.last
                _check(last["layers"] == layers and last["prompt_ops"] > 0 and last["decode_ops"] > 0
                       and last["weight_bytes"] > 0 and weight_bytes in (0, last["weight_bytes"]),
                       "vulkan_placement")
                weight_bytes = last["weight_bytes"]
                prompt_ops += last["prompt_ops"]
                decode_ops += last["decode_ops"]
                vulkan_ops += ops
            if len(reference) == i:
                reference.append(row[0])
            elif row[0] != reference[i]:
                if target != "vulkan":
                    raise _OutputMismatch(i)
                different += 1
            results.append(row[1:])
        _check(engine.alive(), "early_exit")
    finally:
        proc = engine.proc
        engine.close()
        if proc is not None:
            _check(proc.poll() == 0 and engine.proc is None, "child_exit")
    _check(not cancel.is_set(), "cancelled")
    # Exclude the cold probe and independent final input from speed ranking.
    timed = results[1:-1]
    return dict(expert_slots=slots, batch=batch, load_ms=round(load_ms, 2), wall_ms=round(sum(r[0] for r in timed), 2),
                first_ms=round(sum(r[1] for r in timed) / len(timed), 2),
                decode_ms=round(sum(r[2] for r in timed) / sum(r[3] for r in timed), 3),
                tokens=sum(r[3] + 1 for r in timed), holdout_ms=round(results[-1][0], 2),
                **(dict(different=different, questions=len(probes), vulkan_ops=vulkan_ops,
                        prompt_ops=prompt_ops, decode_ops=decode_ops,
                        layers=layers, weight_bytes=weight_bytes) if target == "vulkan" else {}))


def _wins(stock, candidate):
    return (candidate["wall_ms"] <= stock["wall_ms"] * 0.95
            and candidate["first_ms"] <= stock["first_ms"] * 1.10
            and candidate["decode_ms"] <= stock["decode_ms"] * 1.05
            and candidate["load_ms"] + candidate["wall_ms"] <=
            (stock["load_ms"] + stock["wall_ms"]) * 1.10
            and candidate["holdout_ms"] <= stock["holdout_ms"] * 1.10)


def calibrate(cfg, hw, directory, *, before_start, cancel, target="workers", ranking=None, check_heat=None):
    """Compare one axis at a time. Pascal placement changes stay diagnostic."""
    backend = _supported(cfg, hw)
    _check(backend and "_autotune" not in cfg, "unsupported_preset")
    diagnostic = backend == "pascal" and target in _DIAGNOSTIC
    _check(diagnostic or target in _PERSIST[backend], "unsupported_target")
    _check((target == "hot") == (ranking is not None), "ranking")
    _check(not cancel.is_set(), "cancelled")
    vulkan = target == "vulkan"
    destination = Tuning(cfg, hw, directory, backend)
    if vulkan:
        destination.key, destination.adapter, depths = _vulkan_binding(cfg, hw, destination.base, cancel)
        _check(depths, "vulkan_headroom")
    reference = []
    previous = _read(destination.path, None if vulkan else destination.key, backend)
    if previous and previous["key"] != _depth_key(destination.key, previous.get("layers", 0)):
        previous = None
    if previous and not diagnostic:
        _save(destination.path, destination.key, "stock", previous["stock_ms"], previous["target"])
    probes = _probes(cfg, target)

    def run(candidate, config=cfg, layers=0):
        if vulkan and candidate:
            live, _, allowed = _vulkan_binding(cfg, hw, destination.base, cancel)
            _check(layers in allowed, "vulkan_headroom")
            _check(live == destination.key, "vulkan_device_changed")
        result = _run(config, backend, target, candidate, probes, reference, before_start, cancel, ranking,
                      binding=destination.adapter, layers=layers)
        if check_heat is not None:
            check_heat()  # Includes final confirmation, before saving a candidate.
        return result

    depth = 0
    if vulkan:
        rows = [run(False)]
        for count in depths:
            row = run(True, layers=count)
            _check(row["weight_bytes"] > rows[-1]["weight_bytes"], "vulkan_placement")
            rows.append(row)
        # Choose from the screen without using the independent holdout to rank.
        # Prefer the smaller allocation on ties. Re-test and bracket with CPU.
        best = min(rows[1:], key=lambda row: (row["decode_ms"], row["layers"]))
        depth = best["layers"]
        repeat = run(True, layers=depth)
        _check(repeat["weight_bytes"] == best["weight_bytes"], "vulkan_placement")
        rows.extend((repeat, run(False)))
        stock = rows[0], rows[-1]
        # Comparing ms/token cancels changes in answer length. One faster
        # CPU run or a different answer cannot demote a working GPU.
        repeated = not all(gpu["decode_ms"] > cpu["decode_ms"] * 1.05
                           for cpu, gpu in zip(stock, (best, repeat)))
    else:
        rows = [run(candidate) for candidate in (False, True, True, False)]
        stock = (rows[0], rows[3])
        repeated = _wins(stock[0], rows[1]) and _wins(stock[1], rows[2])
    comparison = "repeat_win" if repeated else "no_repeat_win"
    choose = repeated and not diagnostic
    decision = "candidate" if choose else "stock"
    # Never let a cold control inflate the threshold for retiring a slow profile.
    stock_ms = min(r["decode_ms"] for r in stock)
    _check(0 < stock_ms < 60000, "invalid_rate")
    with tempfile.TemporaryDirectory() as stage:
        # A diagnostic only reloads stock, even if both comparisons looked good.
        saved = "workers" if diagnostic else target
        _save(Path(stage) / destination.path.name, destination.key, decision, stock_ms, saved, depth if choose else 0)
        trial = configure(cfg, hw, stage, managed=True, allow_vulkan=vulkan)
        _check("_autotune" in trial, "reload")
        last = run(choose, trial, depth if choose else 0)
        if vulkan and choose:
            _check(last["weight_bytes"] == best["weight_bytes"], "vulkan_placement")
        tuning = trial["_autotune"]
        _check(tuning.source == "local" and tuning.target == saved and tuning.chosen == choose
               and not tuning.rollback, "reload")
    reason = "diagnostic_only" if diagnostic else comparison
    if choose and not vulkan and not all(_wins(control, last) for control in stock):
        decision, reason = "stock", "confirmation_slow"
    _check(not cancel.is_set(), "cancelled")
    _check(_key(cfg, hw, backend) == destination.base, "changed_assets")
    if vulkan:
        _check(_vulkan_binding(cfg, hw, destination.base, cancel)[0] == destination.key, "changed_assets")
    if not diagnostic:
        _save(destination.path, destination.key, decision, stock_ms, target, depth if decision == "candidate" else 0)
    return dict(decision=decision, reason=reason, comparison=comparison, target=target,
                order="sweep" if vulkan else "ABBA",
                **({"layers": depth if decision == "candidate" else 0} if vulkan else {}),
                trials=rows, confirmation=last, confirmed="candidate" if choose else "stock",
                checked_requests=len(probes) * (len(rows) + 1))
