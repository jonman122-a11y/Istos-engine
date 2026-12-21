"""Stdin/stdout session for sequential independent direct requests."""

import copy
import json
import math
import subprocess
import sys
import threading
from contextlib import contextmanager, nullcontext
from time import perf_counter

from . import direct, portable


def _frame(model, args, row, variant, first):
    if (not isinstance(row, dict) or set(row) - {"prompt", "ids", "steps"}
            or ("prompt" in row) == ("ids" in row)
            or ("prompt" in row and not isinstance(row["prompt"], str))
            or ("ids" in row and not isinstance(row["ids"], list))):
        raise ValueError("expected exactly one of prompt or ids and optional steps")
    options = copy.copy(args)
    options.ids = row.get("ids")
    options.steps = row.get("steps", args.steps)
    if type(options.steps) is not int:
        raise ValueError("expected integer steps")
    inputs = direct._inputs(model, options, row.get("prompt"))
    packet = direct._request(
        model, inputs, [variant], index=args.gpu_index, reserve=args.reserve_mib,
        ctx=args.context, steps=options.steps, bench=False, profile=args.profile,
    )
    if first:
        packet = b"FVR1" + packet[4:]
    else:
        packet = (" ".join(map(str, [len(inputs), options.steps, *inputs])) + "\n").encode("ascii")
    return options, inputs, packet


@contextmanager
def session(args, *, monitor=None, env=None, timeout=1200):
    """Yield one blocking request function. Only weights and pipelines persist."""
    if args.device != "direct" or args.ids is not None or args.check:
        raise ValueError("--resident cannot be combined with --ids or --check")
    args = copy.copy(args)
    model, meta, exe = direct._prepare(args)
    exe = portable.local_path(exe)
    variant = args.direct_variant or "adaptive"
    count = 0
    identity = None
    failed = False
    lock = threading.Lock()
    with subprocess.Popen(
        [str(exe)], cwd=exe.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, env=env,
    ) as proc, (monitor(proc) if monitor else nullcontext()):

        def request(row):
            nonlocal count, identity, failed
            with lock:
                if failed or proc.poll() is not None:
                    raise RuntimeError("resident worker closed")
                start = perf_counter()
                options, inputs, packet = _frame(model, args, row, variant, not count)
                # Once a write has started any protocol failure poisons the
                # session. Never retry an ambiguous request with stale state.
                failed = True
                timer = threading.Timer(timeout, proc.kill)
                timer.start()
                try:
                    proc.stdin.write(packet)
                    proc.stdin.flush()
                    line = proc.stdout.readline((1 << 20) + 1)
                finally:
                    timer.cancel()
                    timer.join()
                if len(line) > 1 << 20 or not line.endswith(b"\n"):
                    raise RuntimeError("incomplete resident reply")
                try:
                    data = json.loads(line)
                except (ValueError, UnicodeError):
                    raise RuntimeError("invalid resident reply") from None
                if (not isinstance(data, dict) or data.get("api") != "direct"
                        or not data.get("device") or data.get("request_index") != count + 1
                        or not 0 <= data.get("reset_ms", -1) < math.inf
                        or not 0 <= data.get("load_ms", -1) < math.inf
                        or (data["load_ms"] > 0) != (count == 0)):
                    raise RuntimeError("resident sequence mismatch")
                actual = (data["device"], data["allocated_bytes"], data["free_before"])
                if count and identity != actual:
                    raise RuntimeError("resident allocation changed")
                result = direct._response(model, meta, options, inputs, variant, data, start)
                identity = actual
                count += 1
                failed = False
                return {**result, "request_index": count, "reset_ms": data["reset_ms"],
                        "reused": count > 1}

        try:
            yield request
            if failed:
                raise RuntimeError("resident worker failed")
            if not count:
                # No first frame means the worker is still awaiting the header.
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                return
            proc.stdin.close()
            if proc.wait(timeout=30) or proc.stdout.read(1):
                raise RuntimeError("unexpected resident shutdown")
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            raise


def serve(args):
    """Read JSON objects one at a time. The model loads on the first request."""
    limit = 128 * 1024
    with session(args, timeout=args.timeout) as request:
        while True:
            line = sys.stdin.buffer.readline(limit + 1)
            if not line:
                return
            if len(line) > limit:
                raise ValueError("resident request exceeds 128 KiB")
            try:
                row = json.loads(line.decode("utf8"))
            except (UnicodeError, ValueError, RecursionError):
                raise ValueError("invalid resident JSON") from None
            print(json.dumps(request(row), allow_nan=False), flush=True)
