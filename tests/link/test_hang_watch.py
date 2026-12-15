"""Distinguish worker activity, auxiliary I/O and a blocked diagnostic sink."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def check(mode):
    expected = 0 if mode in ("idle", "reads", "output") else 75
    with tempfile.TemporaryDirectory(prefix="istos-watch-") as folder:
        env = dict(os.environ, QE_LOG="1", QE_LOG_DIR=folder, QE_LOG_LEVEL="info",
                   QE_LOG_STDERR="1" if mode == "copy" else "0", QE_HANG_SECONDS="2")
        env.pop("QE_SERVE_INPUT", None)
        (Path(folder) / "fixture.bin").write_bytes(b"x")
        worker = "input" if mode == "split" else mode
        with subprocess.Popen([sys.argv[1], worker], cwd=folder, env=env,
                              stdin=subprocess.PIPE if worker == "input" else subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE if mode == "blocked" else subprocess.DEVNULL) as proc:
            try:
                if worker == "input":
                    # Force the normal background reader to run while no worker consumes the queue.
                    for _ in range(52):
                        if proc.poll() is not None:
                            break
                        try:
                            if mode == "split":
                                proc.stdin.write(b"STOP\r")
                                proc.stdin.flush()
                                time.sleep(0.025)
                                proc.stdin.write(b"\n")
                            else:
                                proc.stdin.write(b"STOP\n")
                            proc.stdin.flush()
                        except BrokenPipeError:
                            break
                        time.sleep(0.125)
                # Leave the stderr pipe undrained until exit in the blocked case.
                code = proc.wait(timeout=11)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        print(f"{mode} returned {code}, expected {expected}", flush=True)
        if not any(p.stat().st_size for p in Path(folder).glob("istos-*.jsonl")):
            raise RuntimeError("No synthetic journal writes observed")
        return code == expected


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="istos-lines-") as folder:
        env = dict(os.environ, QE_LOG="1", QE_LOG_LEVEL="info", QE_LOG_DIR=folder, QE_LOG_STDERR="0")
        env.pop("QE_SERVE_INPUT", None)
        subprocess.run([sys.argv[1], "lines"], cwd=folder, env=env, input=b"INFO\r\nQUIT\n",
                       check=True, timeout=10)
    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(check, ("busy", "idle", "input", "split", "copy", "blocked", "reads", "output")))
    if not all(outcomes):
        raise SystemExit(1)
