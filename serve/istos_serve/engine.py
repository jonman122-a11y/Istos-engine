"""The Istos engine process and its stdin/stdout line protocol (ENGINE_PROTOCOL_SPEC.md sections 1-3).

One command at a time (the caller holds the request turn); only STOP is sent while a request runs. Engine stderr goes
to the config's "log" file or nowhere; nothing here logs prompt or answer text.
"""
from __future__ import annotations

import logging
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

from . import winjob

LOG = logging.getLogger("istos_serve.engine")

FATAL_PREFIXES = ("ERR verify: timed out at layer ", "ERR verify batch: timed out at layer ",
                  "ERR verify: an earlier window never finished", "ERR verify batch: an earlier window never finished")

FIRST_CHUNK_MAX = 32768       # tokens of the first prompt chunk the silence allowance assumes
SLOWEST_PROMPT_TOK_S = 50.0   # ... read at this rate before the first PP line
PP_SLACK = 3.0                # a later chunk may take this many times the previous one's time
HEARTBEAT_S = 10.0
ERR_DRAIN_S = 0.3
ERR_EXIT_WAIT_S = 5.0


class EngineDied(RuntimeError):
    """The engine is gone (or was ended); the next request starts it again. HTTP 503."""


class EngineSilent(EngineDied):
    """The engine stopped answering and was ended."""


class EngineStarting(RuntimeError):
    """The engine is (re)starting. HTTP 503."""


class EngineRefused(ValueError):
    """The engine refused the request and stays up. HTTP 400."""


class EngineNonFinite(ValueError):
    """The engine ended a request on non-finite logits."""


class EngineStuck(RuntimeError):
    """The engine could not be ended."""


def parse_info(line: str) -> dict:
    out = {}
    for kv in line.split()[1:]:
        k, _, v = kv.partition("=")
        out[k] = int(v) if v.lstrip("-").isdigit() else v
    return out


def parse_done(line: str) -> dict:
    f = line.split()
    d = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
         "decode_ms": float(f[4]), "finish": f[5]}
    if len(f) >= 9:
        d.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
    if len(f) >= 11:
        d.update(hits=int(f[9]), lookups=int(f[10]))
    if len(f) >= 14:
        d.update(ram_blobs=int(f[11]), file_blobs=int(f[12]), file_mb=float(f[13]))
    if len(f) >= 15:
        d.update(prompt_read=int(f[14]))
    if len(f) >= 16:
        d.update(offloaded=int(f[15]))
    return d


def frozen(before: tuple[float, int], now: tuple[float, int], cpu_eps: float = 0.5, io_eps: int = 1 << 20) -> bool:
    return now[0] - before[0] < cpu_eps and now[1] - before[1] < io_eps


class EngineProcess:
    def __init__(self, argv: list[str], cwd: str | None = None, env: dict | None = None, log: str | None = None,
                 silence_s: float = 300.0, ready_s: float = 900.0, stall_s: float = 90.0,
                 start_tries: int = 3, retry_wait_s: float = 15.0, close_wait_s: float = 20.0):
        self.argv = list(argv)
        self.tuning = None
        self.resource_factory = None  # set only by managed Desktop
        self.resources = None
        self.start_cancel = None
        self.cwd, self.env, self.log_path = cwd, env, log
        self.silence_s, self.ready_s, self.stall_s = silence_s, ready_s, stall_s
        self.start_tries, self.retry_wait_s, self.close_wait_s = start_tries, retry_wait_s, close_wait_s
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue | None = None
        self.info: dict = {}
        self.max_context = 0
        self.known_context = 0
        self.can_stop = False
        self.ended = True
        self.starting = False
        self.last: dict = {}
        self.done_seq = 0   # DONE records received: a request's pass has its own record when this moved past it
        self.progress: tuple[int, int] | None = None
        self.reused = 0
        self.last_err: str | None = None
        self.note: str | None = None
        self._log_file = None
        self._wlock = threading.Lock()

    # ---------------------------------------------------------------- lifecycle
    def alive(self) -> bool:
        p = self.proc
        return p is not None and not self.ended and p.poll() is None

    def start(self) -> None:
        """Start the engine (bounded tries) and wait for READY. EngineDied when it never gets there."""
        self.starting = True
        try:
            self.close()
            if self.proc is not None:
                raise EngineStuck("the previous engine is still running")
            if self.tuning is not None:
                self.argv = self.tuning.launch(self.argv)
                if getattr(self.tuning, "adapter", None):
                    from .autotune import vulkan_env
                    self.env = vulkan_env(self.env, self.tuning.adapter, self.tuning.layers)
                elif self.env is not None:
                    self.env.pop("ISTOS_VK_EXPECT", None)
                    self.env.pop("ISTOS_VK_LAYERS", None)
            for attempt in range(self.start_tries):
                try:
                    self._spawn()
                    return
                except EngineDied as e:
                    if self.tuning is not None and self.tuning.chosen:
                        self.tuning.reject()
                        raise
                    if attempt == self.start_tries - 1:
                        raise
                    LOG.warning("engine start failed (try %d of %d): %s", attempt + 1, self.start_tries, e)
                    time.sleep(self.retry_wait_s)
        finally:
            self.starting = False

    def _spawn(self) -> None:
        self.ended, self.max_context, self.note, self.last_err = True, 0, None, None
        if self.resource_factory is not None:
            if self.resources is not None:
                self.resources.close()
            self.resources = self.resource_factory()
            self.resources.attach(self.env)
        self._log_file = open(self.log_path, "a", encoding="utf-8") if self.log_path else None
        try:
            proc = subprocess.Popen([*self.argv], cwd=self.cwd, env=self.env, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=self._log_file or subprocess.DEVNULL,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1)
        except OSError as e:
            self._close_log()
            raise EngineDied(f"the engine could not be started: {e}") from None
        winjob.contain(proc)
        self.proc = proc
        early: queue.Queue = queue.Queue()

        def until_ready():
            try:
                for line in proc.stdout:
                    early.put(line)
                    if line.startswith("READY"):
                        early.put(True)
                        return
            except (OSError, ValueError):
                pass
            early.put(None)

        threading.Thread(target=until_ready, daemon=True, name="istos-ready").start()
        deadline = time.monotonic() + self.ready_s if self.ready_s else None
        info, ctx, can_stop, timed_out = {}, 0, False, False
        while True:
            left = None if deadline is None else deadline - time.monotonic()
            if left is not None and left <= 0:
                timed_out = True
                break
            if self.start_cancel is not None:
                if self.start_cancel.is_set():
                    ctx = 0
                    break
                left = min(0.2, left) if left is not None else 0.2
            try:
                line = early.get(timeout=left)
            except queue.Empty:
                continue
            if line is None or line is True:
                break
            if line.startswith("INFO "):
                info.update(parse_info(line))
            elif line.startswith("READY"):
                f = line.split()
                try:
                    ctx = int(f[1])
                except (IndexError, ValueError):
                    ctx = 0
                can_stop = "stop" in f[2:]
        if ctx <= 0:
            try:
                proc.kill()
                proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if proc.poll() is None:
                raise EngineStuck("the engine failed to stop during startup")
            self._release_pipes(proc)
            self.proc = None
            why = (f"the engine did not report READY within {self.ready_s:.0f} s" if timed_out
                   else f"the engine exited before it was ready (exit code {proc.returncode})")
            raise EngineDied(why)
        self.info, self.max_context, self.can_stop = info, ctx, can_stop
        self.known_context = ctx
        self.lines = queue.Queue()
        threading.Thread(target=self._pump, args=(proc, self.lines), daemon=True, name="istos-pump").start()
        self.ended = False
        LOG.info("engine ready: context %d, engine %s", ctx, info.get("engine"))

    def _pump(self, proc, lines: queue.Queue) -> None:
        last = None
        try:
            for last in proc.stdout:
                if last.startswith(FATAL_PREFIXES):
                    if self.proc is proc:
                        self.note = "unrecoverable engine verification failure"
                        self.ended = True
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                    break
                lines.put(last)
        except (OSError, ValueError):
            pass
        if self.proc is proc:
            self.ended = True
            if last and last.startswith("ERR"):
                self.last_err = last[4:].strip()
        lines.put(None)

    def close(self) -> None:
        """QUIT and stdin EOF, then terminate, then kill (each given close_wait_s). EngineStuck if it survives."""
        if self.resources is not None:
            self.resources.close()
            self.resources = None
        proc = self.proc
        if proc is None:
            return
        try:
            if proc.poll() is None:
                try:
                    with self._wlock:
                        proc.stdin.write("QUIT\n")
                        proc.stdin.flush()
                        proc.stdin.close()
                    proc.wait(timeout=self.close_wait_s)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    proc.terminate()
                    proc.wait(timeout=self.close_wait_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=self.close_wait_s)
            except subprocess.TimeoutExpired:
                raise EngineStuck("the engine is still exiting; try again once it has") from None
        except OSError:
            pass
        finally:
            if proc.poll() is not None:
                self._release_pipes(proc)
                if self.proc is proc:
                    self.proc = None
                    self.ended = True
                    self.progress, self.last, self.reused = None, {}, 0

    def _release_pipes(self, proc) -> None:
        for pipe in (proc.stdin, proc.stdout):
            try:
                pipe.close()
            except (OSError, ValueError, AttributeError):
                pass
        self._close_log()

    def _close_log(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None

    def kill(self, note: str) -> None:
        self.note = note
        self.ended = True
        p = self.proc
        try:
            p.kill()
            p.wait(timeout=20)
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass

    def send(self, line: str) -> None:
        proc = self.proc
        try:
            with self._wlock:
                proc.stdin.write(line + "\n")
                proc.stdin.flush()
        except (OSError, ValueError, AttributeError):
            raise EngineDied("the engine stopped unexpectedly") from None

    def exit_code(self, proc, wait: float = 2.0):
        try:
            return proc.wait(timeout=wait)
        except (subprocess.TimeoutExpired, AttributeError, OSError):
            return None

    # ---------------------------------------------------------------- one request
    def _refusal_or_death(self, msg: str, lines: queue.Queue, proc) -> Exception:
        end = time.monotonic() + ERR_DRAIN_S
        while True:
            left = end - time.monotonic()
            if left <= 0:
                break
            try:
                late = lines.get(timeout=left)
            except queue.Empty:
                break
            if late is None or late.startswith(("DONE", "ERR")):
                break
        deadline = time.monotonic() + ERR_EXIT_WAIT_S
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return EngineDied(f"the engine stopped after an error: {msg}")
            time.sleep(0.05)
        return EngineRefused(msg)

    def _silent(self, what: str) -> EngineSilent:
        self.kill("the engine stopped answering and was ended")
        return EngineSilent(f"{what}; the server ended the engine")

    def generate(self, ids: list[int], max_new: int, keys: str, cancel: threading.Event,
                 embeddings: str | None = None):
        """Yields token ids, and None as a heartbeat (prompt progress, or 10 s of quiet). Closing the generator
        early (or `cancel`) sends STOP and drains to this request's DONE."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        self.progress, self.reused = None, 0
        vulkan_ops = None
        head = f"GENI {int(max_new)}{keys} {embeddings}" if embeddings else f"GEN {int(max_new)}{keys}"
        proc, lines = self.proc, self.lines
        try:
            with self._wlock:
                proc.stdin.write(f"{head} {','.join(str(int(t)) for t in ids)}\n")
                proc.stdin.flush()
        except (OSError, ValueError, AttributeError):
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code(proc)})") from None
        finished = False
        silence = float(self.silence_s or 0)
        allow = silence + min(len(ids), FIRST_CHUNK_MAX) / SLOWEST_PROMPT_TOK_S if silence > 0 else 0.0
        heard = beat = time.monotonic()
        read_to = 0
        stall: dict = {}
        resources = self.resources
        try:
            if resources is not None:
                resources.begin()
            while True:
                if allow > 0 and time.monotonic() - heard >= allow:
                    finished = True
                    raise self._silent(f"the engine said nothing for {time.monotonic() - heard:.0f} s")
                wait = 0.5 if allow <= 0 else max(0.01, min(0.5, allow - (time.monotonic() - heard)))
                try:
                    line = lines.get(timeout=wait)
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if self.stall_s and self.stall_s > 0:
                        self._check_frozen(proc, heard, stall)
                    if time.monotonic() - beat >= HEARTBEAT_S:
                        beat = time.monotonic()
                        yield None
                    continue
                if line is None:
                    finished = True
                    raise EngineDied(self.note or f"the engine stopped unexpectedly (exit code {self.exit_code(proc)})")
                heard = beat = time.monotonic()
                stall.clear()
                if line.startswith("T "):
                    allow = silence
                    if cancel.is_set():
                        return
                    yield int(line[2:])
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        self.progress = (int(f[1]), int(f[2]))
                        rate = float(f[4]) if len(f) >= 5 else 0.0
                        chunk = int(f[1]) - read_to
                        read_to = int(f[1])
                        if silence > 0 and rate > 0 and chunk > 0:
                            allow = max(silence, PP_SLACK * chunk / rate)
                    if cancel.is_set():
                        return
                    yield None
                elif line.startswith("RESUME "):
                    try:
                        read_to = self.reused = int(line.split()[1])
                    except (IndexError, ValueError):
                        pass
                elif line.startswith("VKOPS ") and self.info.get("mode") == "vulkan":
                    values = line[6:].split()
                    if (vulkan_ops is not None or len(values) != 5
                            or any(not x.isascii() or not x.isdecimal() or len(x) > 15 for x in values)):
                        raise EngineDied("invalid Vulkan evidence")
                    total, prompt, decode, layers, size = map(int, values)
                    if (total != prompt + decode or not prompt or not size
                            or self.env.get("ISTOS_VK_LAYERS") != str(layers)):
                        raise EngineDied("invalid Vulkan placement evidence")
                    vulkan_ops = dict(vulkan_ops=total, prompt_ops=prompt, decode_ops=decode,
                                      layers=layers, weight_bytes=size)
                elif line.startswith("DONE"):
                    finished = True
                    self.last = parse_done(line)
                    if self.info.get("mode") == "vulkan" and self.last["finish"] in ("stop", "length"):
                        if not vulkan_ops or (self.last["generated"] > 1 and not vulkan_ops["decode_ops"]):
                            if self.tuning is not None:
                                self.tuning.reject()
                            raise EngineDied("no Vulkan matrix work reported")
                        self.last.update(vulkan_ops)
                    self.done_seq += 1
                    if (self.tuning is not None and not embeddings and not self.reused and not cancel.is_set()
                            and (self.last["finish"] == "nonfinite" or resources is None or not resources.skip_timing())):
                        self.tuning.observe(self.last)
                    if self.last.get("finish") == "nonfinite":
                        raise EngineNonFinite("the engine's logits became non-finite")
                    return
                elif line.startswith("ERR"):
                    finished = True
                    raise self._refusal_or_death(line[4:].strip(), lines, proc)
        finally:
            if resources is not None:
                resources.end()
            if not finished:
                self._stop_and_drain(proc, lines, allow)

    def _stop_and_drain(self, proc, lines, allow: float) -> None:
        if self.can_stop and proc is not None and self.proc is proc:
            try:
                with self._wlock:
                    proc.stdin.write("STOP\n")
                    proc.stdin.flush()
            except (OSError, ValueError):
                pass
        heard = time.monotonic()
        while True:
            left = allow - (time.monotonic() - heard) if allow > 0 else None
            try:
                if left is not None and left <= 0:
                    raise queue.Empty
                line = lines.get(timeout=left)
            except queue.Empty:
                raise self._silent(f"the engine did not finish the request after STOP within {allow:.0f} s") from None
            if line is None or line.startswith("ERR"):
                return
            if line.startswith("DONE"):
                self.last = parse_done(line)
                self.done_seq += 1
                return
            if not self.can_stop:
                heard = time.monotonic()

    def _check_frozen(self, proc, heard: float, state: dict) -> None:
        now_t = time.monotonic()
        age = now_t - heard
        step = min(10.0, self.stall_s)
        if "base" not in state:
            state["base"] = winjob.activity(proc)
            state["idle_since"] = now_t
            state["next"] = now_t + step
            return
        if state["base"] is None or now_t < state["next"]:
            return
        now = winjob.activity(proc)
        if now is None:
            state["next"] = float("inf")
            return
        if not frozen(state["base"], now):
            state["base"] = now
            state["idle_since"] = now_t
        elif now_t - state["idle_since"] >= self.stall_s:
            raise self._silent(f"the engine said nothing for {age:.0f} s and used no CPU or disk (frozen)")
        state["next"] = now_t + step

    # ---------------------------------------------------------------- other commands
    def reset_prefix(self) -> None:
        """Caller holds the service turn. A late acknowledgment must never reach the next GEN."""
        if self.info.get("cpu_prefix") != 1:
            return
        try:
            self.send("RESET")
            if self.lines.get(timeout=5) in ("RESET OK\n", "RESET OK"):
                self.reused = 0
                return
        except (queue.Empty, EngineDied):
            pass
        self.close()
        raise EngineDied("could not verify CPU cache reset")

    def vram(self, reserve_mib: int | None, timeout: float = 30.0) -> str:
        """VRAM is fixed for the live profile: the engine answers ERR (kept for completeness; not sent by default)."""
        self.send("VRAM" if reserve_mib is None else f"VRAM {int(reserve_mib)}")
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise EngineDied("the engine did not answer the VRAM command") from None
        return line or ""


def child_env(cfg: dict) -> dict:
    env = dict(os.environ)
    gpu = cfg.get("gpu")
    if gpu is not None and gpu != "":
        gpus = gpu if isinstance(gpu, list) else [g for g in str(gpu).split(",") if g.strip() != ""]
        if gpus:
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g).strip() for g in gpus)
    for k, v in (cfg.get("env") or {}).items():
        env[str(k)] = str(v)
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    return env


def engine_argv(cfg: dict) -> list[str]:
    cwd = cfg.get("cwd") or "."
    exe = cfg["exe"]
    if not os.path.isabs(exe):
        exe = os.path.abspath(os.path.join(cwd, exe))
    args = [str(a) for a in cfg.get("args") or []]
    if cfg.get("vision") and "--vision" not in args:
        args += ["--vision"]
    return [exe, "--serve", *args]


def from_config(cfg: dict, **overrides) -> EngineProcess:
    silence = cfg.get("engine_silence_s", 300.0)
    if isinstance(silence, bool) or not isinstance(silence, (int, float)) or silence < 0:
        raise ValueError(f'"engine_silence_s" must be a number of seconds >= 0, not {silence!r}')
    kw = dict(silence_s=float(silence), ready_s=float(cfg.get("engine_ready_s", 900.0)),
              stall_s=float(cfg.get("engine_stall_s", 90.0)), start_tries=int(cfg.get("engine_start_tries", 3)),
              retry_wait_s=float(cfg.get("engine_retry_wait_s", 15.0)))
    kw.update(overrides)
    engine = EngineProcess(engine_argv(cfg), cwd=cfg.get("cwd"), env=child_env(cfg), log=cfg.get("log"), **kw)
    if "_autotune" in cfg:
        from .autotune import Tuning
        if isinstance(cfg["_autotune"], Tuning):
            engine.tuning = cfg["_autotune"]
            engine.env = {k: v for k, v in engine.env.items()
                          if not k.upper().startswith(("QE_", "STRATA_", "ISTOS_")) or k in cfg["env"]}
    return engine
